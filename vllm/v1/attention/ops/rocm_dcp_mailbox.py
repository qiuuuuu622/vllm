# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-Graph-safe ROCm gfx950 FlyDSL IPC mailbox for MLA DCP LSE combine."""

from __future__ import annotations

import atexit
import contextlib
from typing import TYPE_CHECKING, Any

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)

# Maximum token capacities empirically verified on 8x MI350X XGMI against
# RCCL DDA IPC all-to-all. For head_dim <= 256 (e.g. v_first D=128), AITER's
# default token_tile switches from 4 to 8 at tokens >= 192, which regresses
# below DDA IPC at B=192; capping small-dim batches at 184 keeps token_tile <= 4
# so every dispatched batch strictly wins.
MAX_ROCM_DCP_MAILBOX_TOKENS = 256
MAX_ROCM_DCP_MAILBOX_SMALL_DIM_TOKENS = 184
# AITER's _row_empty unrolls `range_constexpr(seqs)` at compile time; above
# this bound, pre-mask LSE with Triton and invoke the seqs=0 kernel instead.
MAX_ROCM_DCP_MAILBOX_SEQS = 64

_TOPOLOGY_CACHE: dict[str, bool] = {}
_WORKSPACE_CACHE: dict[tuple[str, int, int, int], Any | None] = {}


def _import_dcp_mailbox() -> tuple[Any, Any] | None:
    try:
        from aiter.ops.flydsl.dcp_mailbox import CombineWorkspace, dcp_lse_combine

        return CombineWorkspace, dcp_lse_combine
    except ImportError:
        return None


def rocm_dcp_mailbox_token_cap(head_dim: int) -> int:
    """Return max token count for which FlyDSL mailbox beats RCCL DDA A2A."""
    return (
        MAX_ROCM_DCP_MAILBOX_SMALL_DIM_TOKENS
        if head_dim <= 256
        else MAX_ROCM_DCP_MAILBOX_TOKENS
    )


def is_rocm_dcp_mailbox_topology(group: Any, device: torch.device) -> bool:
    """Whether `group` is a single-node gfx950 ROCm group with world_size >= 2."""
    world_size = getattr(group, "world_size", 0)
    cpu_group = getattr(group, "cpu_group", None)
    name = getattr(group, "unique_name", "")
    if not (
        current_platform.is_rocm()
        and rocm_aiter_ops.is_enabled()
        and device.type == "cuda"
        and world_size >= 2
        and cpu_group is not None
        and bool(name)
    ):
        return False
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950() or _import_dcp_mailbox() is None:
        return False
    if name in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[name]
    ok = False
    with contextlib.suppress(Exception):
        ok = all(in_the_same_node_as(cpu_group, source_rank=0))
    _TOPOLOGY_CACHE[name] = ok
    return ok


def get_rocm_dcp_mailbox_workspace(
    group: Any,
    device: torch.device,
    heads_per_rank: int,
    head_dim: int,
    max_tokens: int,
    channel_id: int = 0,
) -> Any | None:
    """Return (or create outside graph capture) a cached FlyDSL mailbox workspace."""
    world_size = getattr(group, "world_size", 0)
    head_dim_i = int(head_dim)
    heads_i = int(heads_per_rank)
    cap = min(int(max_tokens), rocm_dcp_mailbox_token_cap(head_dim_i))
    if (
        cap <= 0
        or heads_i <= 0
        or head_dim_i % 4 != 0
        or not (4 * world_size <= head_dim_i <= 4096)
        or not is_rocm_dcp_mailbox_topology(group, device)
    ):
        return None
    key = (group.unique_name, int(channel_id), heads_i, head_dim_i)
    if key in _WORKSPACE_CACHE:
        return _WORKSPACE_CACHE[key]
    # CombineWorkspace.__init__ allocates uncached IPC memory and runs a group
    # barrier, which is forbidden during HIP graph stream capture.
    if torch.cuda.is_current_stream_capturing():
        return None
    mod = _import_dcp_mailbox()
    if mod is None:
        _WORKSPACE_CACHE[key] = None
        return None
    combine_ws_cls, _ = mod
    try:
        ws = combine_ws_cls(
            group, device, heads=heads_i, dim=head_dim_i, max_tokens=cap
        )
        _WORKSPACE_CACHE[key] = ws
        logger.info_once(
            "ROCm FlyDSL DCP mailbox combine enabled (%s, max_t=%d, h=%d, D=%d).",
            key[0],
            cap,
            heads_i,
            head_dim_i,
        )
    except Exception as exc:
        logger.warning_once(
            "ROCm FlyDSL DCP mailbox combine unavailable (%s): %s", key[0], exc
        )
        _WORKSPACE_CACHE[key] = None
    return _WORKSPACE_CACHE[key]


def lookup_rocm_dcp_mailbox_workspace(
    group: Any,
    heads_per_rank: int,
    head_dim: int,
    channel_id: int = 0,
) -> Any | None:
    """Lookup an already-initialized workspace without allocating."""
    name = getattr(group, "unique_name", "")
    if not name:
        return None
    ws = _WORKSPACE_CACHE.get(
        (name, int(channel_id), int(heads_per_rank), int(head_dim))
    )
    return None if ws is None or getattr(ws, "peers", None) is None else ws


def close_rocm_dcp_mailbox_workspaces(group_name: str | None = None) -> None:
    """Close and release cached FlyDSL mailbox workspaces."""
    for key in [k for k in _WORKSPACE_CACHE if group_name in (None, k[0])]:
        ws = _WORKSPACE_CACHE.pop(key, None)
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.close()
    for name in [n for n in _TOPOLOGY_CACHE if group_name in (None, n)]:
        _TOPOLOGY_CACHE.pop(name, None)


def _atexit_close_workspaces() -> None:
    with contextlib.suppress(Exception):
        close_rocm_dcp_mailbox_workspaces()


atexit.register(_atexit_close_workspaces)


def _aligned_3d_bf16(tensor: torch.Tensor) -> bool:
    """Check 8-byte / 4-element alignment required by FlyDSL int32x2 buffer ops."""
    return (
        tensor.ndim == 3
        and tensor.dtype == torch.bfloat16
        and tensor.is_cuda
        and tensor.stride(2) == 1
        and tensor.stride(0) % 4 == 0
        and tensor.stride(1) % 4 == 0
        and tensor.data_ptr() % 8 == 0
    )


def try_rocm_dcp_mailbox_combine(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    *,
    return_lse: bool,
    is_lse_base_on_e: bool,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    out: torch.Tensor | None,
    has_mask: bool,
    mask_fn: Any,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Execute single-kernel FlyDSL DCP LSE combine when eligible, else None."""
    B, H, D = cp_attn_out.shape
    world_size = cp_group.world_size
    if (
        B <= 0
        or world_size < 2
        or H % world_size != 0
        or not _aligned_3d_bf16(cp_attn_out)
        or not cp_attn_lse.is_cuda
        or (out is not None and not _aligned_3d_bf16(out))
    ):
        return None
    cap = rocm_dcp_mailbox_token_cap(D)
    if B > cap:
        return None
    heads_per_rank = H // world_size
    channel_id = dbo_current_ubatch_id()
    ws = get_rocm_dcp_mailbox_workspace(
        cp_group,
        cp_attn_out.device,
        heads_per_rank=heads_per_rank,
        head_dim=D,
        max_tokens=cap,
        channel_id=channel_id,
    )
    if ws is None or B > ws.max_tokens:
        return None
    mod = _import_dcp_mailbox()
    if mod is None:
        return None
    _, dcp_lse_combine = mod

    lse = (
        cp_attn_lse
        if cp_attn_lse.dtype == torch.float32
        else cp_attn_lse.to(torch.float32)
    )
    mb_seq_lens: torch.Tensor | None = None
    mb_qsl: torch.Tensor | None = None
    if has_mask:
        assert seq_lens is not None and query_start_loc is not None
        num_seqs = seq_lens.shape[0]
        if num_seqs == 0:
            lse = torch.full_like(lse, float("-inf"))
        elif (
            num_seqs <= MAX_ROCM_DCP_MAILBOX_SEQS
            and seq_lens.is_cuda
            and query_start_loc.is_cuda
            and seq_lens.dtype == torch.int32
            and query_start_loc.dtype == torch.int32
            and seq_lens.is_contiguous()
            and query_start_loc.is_contiguous()
        ):
            mb_seq_lens = seq_lens
            mb_qsl = query_start_loc
        else:
            lse = lse.clone().contiguous()
            mask_fn(lse, seq_lens, query_start_loc)

    return dcp_lse_combine(
        ws,
        cp_attn_out,
        lse,
        return_lse=return_lse,
        base_e=is_lse_base_on_e,
        seq_lens=mb_seq_lens,
        query_start_loc=mb_qsl,
        res=out,
    )
