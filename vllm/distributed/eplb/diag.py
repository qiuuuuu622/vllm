# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, zero-hot-path-overhead EPLB + Grouped GEMM + CG padding diagnostics.

Controlled by:
- ``VLLM_D28_EPLB_GEMM_DIAG_INTERVAL`` (default ``0`` = disabled).
- ``VLLM_D28_EPLB_GEMM_DIAG_PATH`` (default
  ``/tmp/vllm_eplb_gemm_diag_rank{rank}.jsonl``).

All GPU reads are non-blocking copies guarded by ``torch.Event`` and polled
outside CUDA Graph capture/replay.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from collections.abc import Sequence
from typing import Any

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.torch_utils import PIN_MEMORY

logger = init_logger(__name__)


def _copy_to_cpu_non_blocking(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type == "cpu":
        return tensor.detach().clone()
    dst = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=PIN_MEMORY)
    dst.copy_(tensor, non_blocking=True)
    return dst


_DEFAULT_DIAG_PATH = "/tmp/vllm_eplb_gemm_diag_rank{rank}.jsonl"
_THREAD_STATE = threading.local()
_STANDALONE_LOCK = threading.Lock()


def compute_layer_gemm_metrics(
    layer_loads: torch.Tensor,
    ep_size: int,
) -> dict[str, float]:
    """Compute exact token skew, Humming M-tile skew, and padding ratios.

    Args:
        layer_loads: 1D tensor of per-physical-expert token counts of length
            ``ep_size * slots_per_rank`` (CPU).
        ep_size: Number of EP ranks.

    """
    if ep_size <= 0 or layer_loads.numel() == 0 or layer_loads.numel() % ep_size != 0:
        return {
            "token_skew": 1.0,
            "tile_skew_64": 1.0,
            "tile_skew_128": 1.0,
            "padding_pct_64": 0.0,
            "padding_pct_128": 0.0,
        }

    tok = layer_loads.detach().to(device="cpu", dtype=torch.int64).clamp_min(0)
    tok = tok.reshape(ep_size, -1)
    rank_tokens = tok.sum(dim=-1).to(torch.float64)
    mean_rank_tokens = float(rank_tokens.mean().item())
    max_rank_tokens = float(rank_tokens.max().item())
    token_skew = max_rank_tokens / mean_rank_tokens if mean_rank_tokens > 0.0 else 1.0
    total_tokens = float(tok.sum().item())

    out: dict[str, float] = {"token_skew": token_skew}
    for tile_m in (64, 128):
        tiles = (tok + (tile_m - 1)) // tile_m
        rank_tiles = tiles.sum(dim=-1).to(torch.float64)
        mean_tiles = float(rank_tiles.mean().item())
        max_tiles = float(rank_tiles.max().item())
        tile_skew = max_tiles / mean_tiles if mean_tiles > 0.0 else 1.0
        total_tile_slots = float(tiles.sum().item() * tile_m)
        padding_pct = (
            (total_tile_slots - total_tokens) / total_tile_slots
            if total_tile_slots > 0.0
            else 0.0
        )
        out[f"tile_skew_{tile_m}"] = tile_skew
        out[f"padding_pct_{tile_m}"] = padding_pct
    return out


def compute_migration_metrics(
    old_physical_to_logical_map: torch.Tensor,
    new_physical_to_logical_map: torch.Tensor,
    logical_loads: torch.Tensor,
    ep_size: int,
    selected_layers: Sequence[int],
    cycle: int,
    bypassed_max_layers: bool,
) -> dict[str, Any]:
    """Compute migration volume and before/after imbalance for a cycle."""
    from .eplb_state import rank_load_imbalance

    old_cpu = old_physical_to_logical_map.detach().to(device="cpu", dtype=torch.long)
    new_cpu = new_physical_to_logical_map.detach().to(device="cpu", dtype=torch.long)
    loads_cpu = logical_loads.detach().to(device="cpu", dtype=torch.float32)

    before_imb = rank_load_imbalance(old_cpu, loads_cpu, ep_size)
    selected_list = list(selected_layers)
    if selected_list:
        effective_map = old_cpu.clone()
        for layer_idx in selected_list:
            effective_map[layer_idx] = new_cpu[layer_idx]
        after_imb = rank_load_imbalance(effective_map, loads_cpu, ep_size)
    else:
        after_imb = before_imb

    experts_moved = 0
    if ep_size > 0 and old_cpu.shape[1] % ep_size == 0:
        slots_per_rank = old_cpu.shape[1] // ep_size
        for layer_idx in selected_list:
            old_ranks = old_cpu[layer_idx].reshape(ep_size, slots_per_rank).tolist()
            new_ranks = new_cpu[layer_idx].reshape(ep_size, slots_per_rank).tolist()
            for r in range(ep_size):
                old_set = {x for x in old_ranks[r] if x >= 0}
                new_set = {x for x in new_ranks[r] if x >= 0}
                experts_moved += len(new_set - old_set)

    return {
        "cycle": int(cycle),
        "layers_migrated": len(selected_list),
        "experts_moved": int(experts_moved),
        "before_imb": float(before_imb),
        "after_imb": float(after_imb),
        "bypassed_max_layers": bool(bypassed_max_layers),
    }


def compute_cg_padding_metrics(
    *,
    raw_num_tokens: int,
    cg_padded_tokens: int,
    dp_max_tokens: int,
    dp_raw_sum: int,
    dp_size: int,
) -> dict[str, Any]:
    """Compute cross-DP CUDA Graph padding metrics (#25) on CPU."""
    live_ranks = max(1, int(dp_size))
    dp_pad_ratio = (
        float(cg_padded_tokens * live_ranks) / float(dp_raw_sum)
        if dp_raw_sum > 0
        else 1.0
    )
    return {
        "raw_num_tokens": int(raw_num_tokens),
        "cg_padded_tokens": int(cg_padded_tokens),
        "dp_max_tokens": int(dp_max_tokens),
        "dp_raw_sum": int(dp_raw_sum),
        "dp_pad_ratio": float(dp_pad_ratio),
    }


def record_step_context(*, phase: str, dp_rank: int) -> None:
    """Record current step's phase ('prefill'|'decode') and dp_rank."""
    _THREAD_STATE.phase = phase
    _THREAD_STATE.dp_rank = int(dp_rank)


def record_step_actual_chunks(chunks: list[int]) -> None:
    """Record actual per-chunk token counts from Prefill adaptive chunk pipeline."""
    _THREAD_STATE.actual_chunks = [int(c) for c in chunks]


def record_step_cg_padding(
    *,
    raw_num_tokens: int,
    cg_padded_tokens: int,
    dp_max_tokens: int,
    dp_raw_sum: int,
    dp_size: int,
) -> None:
    """Record cross-DP CUDA Graph padding stats for the active step."""
    _THREAD_STATE.cg_padding = compute_cg_padding_metrics(
        raw_num_tokens=raw_num_tokens,
        cg_padded_tokens=cg_padded_tokens,
        dp_max_tokens=dp_max_tokens,
        dp_raw_sum=dp_raw_sum,
        dp_size=dp_size,
    )


def consume_step_extras() -> tuple[
    str, int | None, list[int] | None, dict[str, Any] | None
]:
    """Consume and clear per-step extras recorded outside CG replay."""
    phase = getattr(_THREAD_STATE, "phase", "decode")
    dp_rank = getattr(_THREAD_STATE, "dp_rank", None)
    actual_chunks = getattr(_THREAD_STATE, "actual_chunks", None)
    cg_padding = getattr(_THREAD_STATE, "cg_padding", None)
    _THREAD_STATE.actual_chunks = None
    _THREAD_STATE.cg_padding = None
    return phase, dp_rank, actual_chunks, cg_padding


def reset_diag_thread_state() -> None:
    """Reset thread-local diagnostic buffers (useful in unit tests)."""
    _THREAD_STATE.phase = "decode"
    _THREAD_STATE.dp_rank = None
    _THREAD_STATE.actual_chunks = None
    _THREAD_STATE.cg_padding = None


def resolve_diag_path(rank: int) -> str | None:
    """Resolve JSONL output path for a given rank."""
    template = envs.VLLM_D28_EPLB_GEMM_DIAG_PATH or _DEFAULT_DIAG_PATH
    if "{rank}" in template:
        return template.replace("{rank}", str(rank))
    return template if rank == 0 else None


def _append_jsonl(path: str | None, records: Sequence[dict[str, Any]]) -> None:
    if not path or not records:
        return
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = "".join(
            json.dumps(rec, separators=(",", ":")) + "\n" for rec in records
        )
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(payload)
    except OSError:
        logger.warning_once("Failed to write D28 EPLB/GEMM diag JSONL to %s", path)


def maybe_emit_standalone_step_diag(
    *,
    step: int,
    dp_rank: int,
    ep_size: int,
) -> None:
    """Emit CG-padding / chunk diagnostics on runners where EPLB is disabled."""
    interval = envs.VLLM_D28_EPLB_GEMM_DIAG_INTERVAL
    if interval <= 0:
        return
    phase, rec_dp_rank, actual_chunks, cg_padding = consume_step_extras()
    if step % interval != 0:
        return
    rank = dp_rank if rec_dp_rank is None else rec_dp_rank
    record: dict[str, Any] = {
        "step": int(step),
        "phase": phase,
        "dp_rank": int(rank),
        "ep_size": int(ep_size),
        "layer_idx": -1,
        "actual_chunks": actual_chunks,
        "cg_padding": cg_padding,
    }
    with _STANDALONE_LOCK:
        _append_jsonl(resolve_diag_path(rank), [record])


class EplbGemmDiagCollector:
    """Async-safe per-layer EPLB + Grouped GEMM + CG padding JSONL collector."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: deque[tuple[torch.Event | None, dict[str, Any]]] = deque()
        self._migration_cycles: dict[str, int] = {}
        self._last_migration: dict[str, dict[str, Any]] = {}

    def record_migration(
        self,
        *,
        model_name: str,
        old_physical_to_logical_map: torch.Tensor,
        new_physical_to_logical_map: torch.Tensor,
        logical_loads: torch.Tensor,
        ep_size: int,
        selected_layers: Sequence[int],
        bypassed_max_layers: bool,
        dp_rank: int = 0,
        step: int = 0,
    ) -> dict[str, Any]:
        """Record a migration cycle summary and store it for JSONL emission."""
        with self._lock:
            cycle = self._migration_cycles.get(model_name, 0) + 1
            self._migration_cycles[model_name] = cycle
        mig = compute_migration_metrics(
            old_physical_to_logical_map=old_physical_to_logical_map,
            new_physical_to_logical_map=new_physical_to_logical_map,
            logical_loads=logical_loads,
            ep_size=ep_size,
            selected_layers=selected_layers,
            cycle=cycle,
            bypassed_max_layers=bypassed_max_layers,
        )
        with self._lock:
            self._last_migration[model_name] = mig
            _append_jsonl(
                resolve_diag_path(dp_rank),
                [
                    {
                        "event": "migration",
                        "step": int(step),
                        "dp_rank": int(dp_rank),
                        "ep_size": int(ep_size),
                        "model_name": model_name,
                        "migrations": mig,
                    }
                ],
            )
        return mig

    def enqueue_step(
        self,
        *,
        step: int,
        ep_rank: int,
        ep_size: int,
        model_entries: Sequence[tuple[str, torch.Tensor, torch.Tensor | None, int]],
    ) -> None:
        """Snapshot per-step loads non-blocking and schedule JSONL emission.

        `model_entries` holds `(model_name, synced_load_pass, phy2log, num_logical)`.
        Never calls `.item()` or blocking `.cpu()` on CUDA tensors.
        """
        phase, rec_dp_rank, actual_chunks, cg_padding = consume_step_extras()
        dp_rank = ep_rank if rec_dp_rank is None else rec_dp_rank
        path = resolve_diag_path(dp_rank)
        if not path:
            return

        has_cuda = False
        staged: list[tuple[str, torch.Tensor, torch.Tensor | None, int]] = []
        for model_name, load_pass, phy2log, num_logical in model_entries:
            if load_pass.device.type != "cpu":
                has_cuda = True
            load_cpu = _copy_to_cpu_non_blocking(load_pass)
            phy_cpu: torch.Tensor | None = None
            if dp_rank == 0 and phy2log is not None and 0 < num_logical <= 512:
                if phy2log.device.type != "cpu":
                    has_cuda = True
                phy_cpu = _copy_to_cpu_non_blocking(phy2log)
            staged.append((model_name, load_cpu, phy_cpu, num_logical))

        with self._lock:
            migrations_snapshot = dict(self._last_migration)

        item = {
            "path": path,
            "step": int(step),
            "phase": phase,
            "dp_rank": int(dp_rank),
            "ep_size": int(ep_size),
            "actual_chunks": actual_chunks,
            "cg_padding": cg_padding,
            "migrations": migrations_snapshot,
            "models": staged,
        }
        if has_cuda:
            copied = torch.Event()
            copied.record()
            self._pending.append((copied, item))
        else:
            self._write_item(item)

    def poll_and_write(self, *, block: bool = False) -> int:
        """Drain completed async copies and write JSONL records."""
        written = 0
        while self._pending:
            copied, item = self._pending[0]
            if copied is not None:
                if block:
                    copied.synchronize()
                elif not copied.query():
                    break
            self._pending.popleft()
            written += self._write_item(item)
        return written

    def _write_item(self, item: dict[str, Any]) -> int:
        records: list[dict[str, Any]] = []
        ep_size: int = item["ep_size"]
        dp_rank: int = item["dp_rank"]
        for model_name, load_cpu, phy_cpu, num_logical in item["models"]:
            num_layers = int(load_cpu.shape[0])
            mig = item["migrations"].get(model_name)
            for layer_idx in range(num_layers):
                layer_load = load_cpu[layer_idx]
                metrics = compute_layer_gemm_metrics(layer_load, ep_size)
                rec: dict[str, Any] = {
                    "step": item["step"],
                    "phase": item["phase"],
                    "dp_rank": dp_rank,
                    "ep_size": ep_size,
                    "model_name": model_name,
                    "layer_idx": layer_idx,
                    **metrics,
                    "migrations": mig,
                    "actual_chunks": item["actual_chunks"],
                    "cg_padding": item["cg_padding"],
                }
                if dp_rank == 0 and phy_cpu is not None and num_logical > 0:
                    phy_row = phy_cpu[layer_idx].to(torch.long)
                    valid = phy_row >= 0
                    logical = torch.zeros(num_logical, dtype=torch.int64)
                    logical.scatter_add_(
                        0,
                        phy_row[valid],
                        layer_load[valid].to(torch.int64).clamp_min(0),
                    )
                    rec["logical_tokens"] = logical.tolist()
                records.append(rec)
        with self._lock:
            _append_jsonl(item["path"], records)
        return len(records)
