# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disk-cached startup upper-envelope calibration for PCIe IPC collectives."""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import math
import os
import statistics
import tempfile
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

ENVELOPE_CACHE_SCHEMA_VERSION = 4
_DEFAULT_WARMUP_ITERS = 5
_DEFAULT_TIMED_ITERS = 15
_DEFAULT_CUDAGRAPH_BURST_OPS = 8
_MAX_COARSE_PROBES = 12
_MAX_REFINE_STEPS = 4
_OUTLIER_CONFIRM_ROUNDS = 2

TimerFn = Callable[[Callable[[], Any], torch.device], float]

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class StrategyCurve(Generic[_T]):
    """The choice measured at the probe point nearest a size (zero runtime
    overhead): a piecewise-constant curve over token counts or bytes."""

    points: tuple[int, ...]
    choices: tuple[_T, ...]

    @classmethod
    def from_items(cls, items: Iterable[tuple[int, _T]]) -> StrategyCurve[_T]:
        ordered = sorted({int(k): v for k, v in items if int(k) > 0}.items())
        return cls(tuple(k for k, _ in ordered), tuple(v for _, v in ordered))

    @classmethod
    def from_list(
        cls, raw: Any, validator: Callable[[Any], bool]
    ) -> StrategyCurve[Any] | None:
        """Parse `to_list` output, or None when malformed or empty."""
        if not isinstance(raw, list) or not raw:
            return None
        items: list[tuple[int, Any]] = []
        for entry in raw:
            if (
                not isinstance(entry, (list, tuple))
                or len(entry) != 2
                or not isinstance(entry[0], int)
                or isinstance(entry[0], bool)
                or not validator(entry[1])
            ):
                return None
            items.append((entry[0], entry[1]))
        return cls.from_items(items)

    def lookup(self, size: int) -> _T:
        idx = bisect_left(self.points, size)
        if idx == 0:
            return self.choices[0]
        if idx >= len(self.points):
            return self.choices[-1]
        return (
            self.choices[idx - 1]
            if (size - self.points[idx - 1]) <= (self.points[idx] - size)
            else self.choices[idx]
        )

    def to_list(self) -> list[list[Any]]:
        return [[p, c] for p, c in zip(self.points, self.choices)]


_VALID_ENVELOPE_CODECS = frozenset({"bf16", "int8", "fallback"})


@dataclass(frozen=True, slots=True)
class EnvelopeDecision:
    """Calibrated per-width decision curve mapping row count -> use PCIe IPC."""

    points: tuple[tuple[int, bool], ...]
    max_winning_rows: int
    codecs: tuple[tuple[int, str], ...] = ()

    @classmethod
    def from_points(cls, points: Iterable[tuple[int, bool]]) -> EnvelopeDecision:
        deduped = {int(rows): bool(win) for rows, win in points if int(rows) > 0}
        ordered = tuple(sorted(deduped.items()))
        max_win = max((rows for rows, win in ordered if win), default=0)
        return cls(points=ordered, max_winning_rows=max_win)

    @classmethod
    def from_codec_points(
        cls, points: Iterable[tuple[int, str | None]]
    ) -> EnvelopeDecision:
        deduped: dict[int, str | None] = {}
        for rows, choice in points:
            r = int(rows)
            if r <= 0:
                continue
            if choice is not None and choice not in ("bf16", "int8"):
                raise ValueError(f"Unsupported envelope codec choice {choice!r}")
            deduped[r] = choice
        ordered = tuple(sorted(deduped.items()))
        bool_points = tuple((r, c is not None) for r, c in ordered)
        codec_points = tuple(
            (r, c if c is not None else "fallback") for r, c in ordered
        )
        max_win = max((r for r, c in ordered if c is not None), default=0)
        return cls(points=bool_points, max_winning_rows=max_win, codecs=codec_points)

    def allows(self, rows: int) -> bool:
        """Whether `rows` should dispatch to FlashInfer PCIe IPC."""
        if rows <= 0 or not self.points or rows > self.max_winning_rows:
            return False
        idx = bisect_left(self.points, (rows, False))
        if idx < len(self.points) and self.points[idx][0] == rows:
            return self.points[idx][1]
        if idx == 0:
            return self.points[0][1]
        if idx >= len(self.points):
            return self.points[-1][1]
        lo_rows, lo_win = self.points[idx - 1]
        hi_rows, hi_win = self.points[idx]
        return lo_win if (rows - lo_rows) <= (hi_rows - rows) else hi_win

    def codec_for(self, rows: int, default_codec: str = "bf16") -> str | None:
        """Return winning wire codec (`"bf16"` / `"int8"`) for `rows`, or None."""
        if rows <= 0 or not self.points or rows > self.max_winning_rows:
            return None
        if not self.codecs:
            return default_codec if self.allows(rows) else None
        idx = bisect_left(self.codecs, (rows, ""))
        if idx < len(self.codecs) and self.codecs[idx][0] == rows:
            choice = self.codecs[idx][1]
        elif idx == 0:
            choice = self.codecs[0][1]
        elif idx >= len(self.codecs):
            choice = self.codecs[-1][1]
        else:
            lo_rows, lo_codec = self.codecs[idx - 1]
            hi_rows, hi_codec = self.codecs[idx]
            choice = lo_codec if (rows - lo_rows) <= (hi_rows - rows) else hi_codec
        return None if choice == "fallback" else choice

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "points": [[rows, win] for rows, win in self.points],
            "max_winning_rows": self.max_winning_rows,
        }
        if self.codecs:
            payload["codecs"] = [[rows, choice] for rows, choice in self.codecs]
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EnvelopeDecision | None:
        pts_raw = raw.get("points")
        if not isinstance(pts_raw, list):
            return None
        parsed: list[tuple[int, bool]] = []
        for item in pts_raw:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not isinstance(item[0], int)
                or isinstance(item[0], bool)
                or not isinstance(item[1], bool)
            ):
                return None
            parsed.append((item[0], item[1]))
        if "codecs" in raw:
            codecs_raw = raw["codecs"]
            if not isinstance(codecs_raw, list) or not codecs_raw:
                return None
            parsed_codecs: list[tuple[int, str | None]] = []
            for item in codecs_raw:
                if (
                    not isinstance(item, (list, tuple))
                    or len(item) != 2
                    or not isinstance(item[0], int)
                    or isinstance(item[0], bool)
                    or not isinstance(item[1], str)
                    or item[1] not in _VALID_ENVELOPE_CODECS
                ):
                    return None
                parsed_codecs.append(
                    (item[0], None if item[1] == "fallback" else item[1])
                )
            return cls.from_codec_points(parsed_codecs)
        return cls.from_points(parsed)


def select_probe_buckets(
    candidates: Sequence[int],
    cap_rows: int,
    *,
    max_points: int = _MAX_COARSE_PROBES,
) -> tuple[int, ...]:
    """Select sorted, log-spaced probe row counts `<= cap_rows` from `candidates`."""
    eligible = sorted({int(r) for r in candidates if 0 < int(r) <= cap_rows})
    if not eligible or len(eligible) <= max_points:
        return tuple(eligible)
    selected = [eligible[0]]
    if max_points > 2:
        lo_log = math.log(eligible[0])
        hi_log = math.log(eligible[-1])
        for i in range(1, max_points - 1):
            target = math.exp(lo_log + (hi_log - lo_log) * i / (max_points - 1))
            idx = bisect_left(eligible, target)
            if idx == 0:
                cand = eligible[0]
            elif idx >= len(eligible):
                cand = eligible[-1]
            else:
                prev_v, next_v = eligible[idx - 1], eligible[idx]
                cand = (
                    prev_v if abs(prev_v - target) <= abs(next_v - target) else next_v
                )
            if cand != selected[-1]:
                selected.append(cand)
    if selected[-1] != eligible[-1]:
        selected.append(eligible[-1])
    return tuple(selected)


def make_calibration_input(
    numel: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    rank: int = 0,
) -> torch.Tensor:
    """Allocate a deterministic non-zero calibration input buffer.

    Dense pseudo-random activations prevent GPU L2/DRAM zero-compression from
    artificially accelerating NCCL over copy-engine collectives and avoid
    degenerate zero block scales when calibrating INT8 collectives.
    """
    buf = torch.empty(numel, dtype=dtype, device=device)
    if not dtype.is_floating_point:
        return buf.fill_(1)
    gen = torch.Generator(device=buf.device)
    gen.manual_seed(0x5A17 + int(rank))
    if buf.device.type != "cuda" and numel > 4096:
        tile = torch.randn(4096, dtype=dtype, device=buf.device, generator=gen).mul_(
            0.25
        )
        reps = (numel + 4095) // 4096
        buf.copy_(tile.repeat(reps)[:numel])
        return buf
    return buf.normal_(0.0, 0.25, generator=gen)


def time_cuda_op(
    fn: Callable[[], Any],
    device: torch.device,
    *,
    warmup: int = _DEFAULT_WARMUP_ITERS,
    iters: int = _DEFAULT_TIMED_ITERS,
) -> float:
    """Measure mean eager GPU execution latency of `fn` in microseconds.

    Uses `statistics.fmean` rather than median so bimodal PCIe fabric collapses
    are reflected in expected latency.
    """
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize(device)
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for start, end in events:
        start.record()
        fn()
        end.record()
    torch.accelerator.synchronize(device)
    samples_us = [start.elapsed_time(end) * 1000.0 for start, end in events]
    return float(statistics.fmean(samples_us))


def time_cuda_op_cudagraph(
    fn: Callable[[], Any],
    device: torch.device,
    *,
    warmup: int = 3,
    replay_warmup: int = 2,
    iters: int = _DEFAULT_TIMED_ITERS,
    burst_ops: int = _DEFAULT_CUDAGRAPH_BURST_OPS,
    capture_stream: torch.cuda.Stream | None = None,
    graph_pool: tuple[int, int] | None = None,
) -> float:
    """Measure mean per-op CUDA Graph replay latency of `fn` in microseconds.

    Captures `burst_ops` consecutive `fn()` invocations inside one CUDA Graph
    and amortizes each replay sample by `/ burst_ops` so multi-layer PCIe
    posted-write saturation and copy-engine/graph-node queuing overhead match
    sustained decode CUDA Graph replay. Uses `statistics.fmean` rather than
    median so bimodal PCIe fabric collapses are reflected in expected latency.
    """
    if isinstance(burst_ops, bool) or burst_ops < 1:
        raise ValueError(f"burst_ops must be >= 1, got {burst_ops!r}")
    if capture_stream is None:
        curr = torch.cuda.current_stream(device)
        if curr == torch.cuda.default_stream(device):
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(curr)
        else:
            stream = curr
    else:
        stream = capture_stream

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
        torch.accelerator.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                for _ in range(burst_ops):
                    fn()
            for _ in range(replay_warmup):
                graph.replay()
            torch.accelerator.synchronize(device)
            events = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(iters)
            ]
            for start, end in events:
                start.record(stream)
                graph.replay()
                end.record(stream)
            torch.accelerator.synchronize(device)
            samples_us = [
                (start.elapsed_time(end) * 1000.0) / burst_ops for start, end in events
            ]
            return float(statistics.fmean(samples_us))
        finally:
            with suppress(Exception):
                torch.accelerator.synchronize(device)
            with suppress(Exception):
                graph.reset()
            del graph


def _format_tune_version(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, int) and not isinstance(raw, bool):
        return str(raw)
    if (
        isinstance(raw, (tuple, list))
        and raw
        and all(isinstance(v, int) and not isinstance(v, bool) for v in raw)
    ):
        return ".".join(str(v) for v in raw)
    return ""


def _resolve_fi_tune_version(workspace: Any | None) -> str:
    if workspace is not None:
        version = _format_tune_version(getattr(workspace, "tune_version", None))
        if version:
            return version
    with suppress(Exception):
        pcie_ipc_tuning = importlib.import_module("flashinfer.comm.pcie_ipc_tuning")
        base_ver = getattr(pcie_ipc_tuning, "PCIE_IPC_TUNE_VERSION", None)
        memop_ver = getattr(pcie_ipc_tuning, "_PCIE_IPC_MEMOP_TUNE_VERSION", None)
        version = _format_tune_version((base_ver, memop_ver))
        if version:
            return version
        return _format_tune_version(base_ver)
    return ""


def _resolve_fi_int8_tune_version(workspace: Any | None) -> str:
    if workspace is not None:
        version = _format_tune_version(getattr(workspace, "int8_tune_version", None))
        if version:
            return version
    with suppress(Exception):
        pcie_ipc_tuning = importlib.import_module("flashinfer.comm.pcie_ipc_tuning")
        return _format_tune_version(
            getattr(pcie_ipc_tuning, "PCIE_IPC_INT8_TUNE_VERSION", None)
        )
    return ""


@functools.cache
def _nccl_version() -> str:
    """Version of the NCCL library pynccl loads; empty without one."""
    from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

    try:
        return NCCLLibrary().ncclGetVersion()
    except Exception:  # CPU builds and hosts without NCCL
        return ""


def _nccl_settings() -> dict[str, str]:
    """`NCCL_*` variables, which steer the NCCL baselines being calibrated
    (`NCCL_ALGO`, `NCCL_PROTO`, channel counts, ...), except NCCL's logging
    settings."""
    return {
        name: value
        for name, value in os.environ.items()
        if name.startswith("NCCL_") and not name.startswith("NCCL_DEBUG")
    }


def _normalize_fi_env_flag(raw: str | None) -> str:
    """Normalize a FlashInfer boolean/int env flag to canonical `"0"`, `"1"`,
    or stripped lowercase text so equivalent spellings share one cache key."""
    val = (raw or "").strip().lower()
    if val in ("", "0", "false", "no", "off"):
        return "0"
    if val in ("1", "true", "yes", "on"):
        return "1"
    return val


def _fi_pcie_ipc_settings() -> dict[str, str]:
    """FlashInfer PCIe IPC runtime switches that alter kernel selection or
    latency (`LAMPORT_4P4`, SM90+ `ENABLE_PDL`, and `TUNING`)."""
    return {
        "FLASHINFER_PCIE_IPC_LAMPORT_4P4": _normalize_fi_env_flag(
            os.environ.get("FLASHINFER_PCIE_IPC_LAMPORT_4P4", "")
        ),
        "FLASHINFER_PCIE_IPC_ENABLE_PDL": _normalize_fi_env_flag(
            os.environ.get("FLASHINFER_PCIE_IPC_ENABLE_PDL", "")
        ),
        "FLASHINFER_PCIE_IPC_TUNING": _normalize_fi_env_flag(
            os.environ.get("FLASHINFER_PCIE_IPC_TUNING", "")
        ),
    }


def fi_pcie_ipc_lamport_4p4_enabled() -> bool:
    """Whether `FLASHINFER_PCIE_IPC_LAMPORT_4P4` is enabled."""
    return _fi_pcie_ipc_settings()["FLASHINFER_PCIE_IPC_LAMPORT_4P4"] == "1"


def build_env_signature(
    device: torch.device,
    world_size: int,
    group: Any,
    workspace: Any | None = None,
) -> dict[str, Any]:
    """Build hardware, topology, and NCCL environment signature for cache keys."""
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = str(device)

    sig_parts: list[str] = []
    if dist.is_initialized() and isinstance(group, ProcessGroup):
        with suppress(Exception):
            ranks = dist.get_process_group_ranks(group)
            sig_parts.append("ranks=" + "-".join(str(r) for r in ranks))
    if workspace is not None:
        fp = getattr(workspace, "placement_fingerprint", None)
        if isinstance(fp, str) and fp:
            sig_parts.append(f"fp={fp}")
        ordered = getattr(workspace, "ordered_4plus4", None)
        if isinstance(ordered, bool):
            sig_parts.append(f"4p4={int(ordered)}")
        profile = getattr(workspace, "profile", None)
        if isinstance(profile, str) and profile:
            sig_parts.append(f"profile={profile}")
        slow_hops = getattr(workspace, "ce_slow_hops", None)
        if isinstance(slow_hops, int) and not isinstance(slow_hops, bool):
            sig_parts.append(f"hops={slow_hops}")

    return {
        "gpu_name": gpu_name,
        "world_size": int(world_size),
        "ranks_or_numa_sig": "|".join(sig_parts) if sig_parts else f"ws={world_size}",
        "nccl_version": _nccl_version(),
        "nccl_settings": _nccl_settings(),
        "fi_tune_version": _resolve_fi_tune_version(workspace),
        "fi_pcie_ipc_settings": _fi_pcie_ipc_settings(),
    }


def make_cache_entry_id(prefix: str, key_fields: dict[str, Any]) -> str:
    canonical = json.dumps(key_fields, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode()).hexdigest()[:16]
    return f"{prefix}:{digest}"


def envelope_cache_path(tune_cache: Path) -> Path:
    """Companion envelope calibration JSON co-located with `tune_cache`."""
    return tune_cache.with_name(f"{tune_cache.stem}_envelope.json")


def load_json_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable calibration cache %s: %s", path, exc)
        return {}
    return raw if isinstance(raw, dict) else {}


def save_json_cache(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_path = tempfile.mkstemp(
        dir=path.parent, suffix=".tmp", prefix=f".{path.name}."
    )
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(contents)
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_path)
        raise


def broadcast_from_group_rank0(
    obj: Any,
    group: Any,
    rank: int,
    *,
    world_size: int = 1,
) -> Any:
    """Broadcast `obj` from rank 0 of `group` so every rank agrees identically."""
    if world_size <= 1 or group is None:
        return obj
    if dist.is_initialized() and isinstance(group, ProcessGroup):
        ranks = dist.get_process_group_ranks(group)
        payload = [obj if rank == 0 else None]
        dist.broadcast_object_list(payload, src=ranks[0], group=group)
        return payload[0]
    from vllm.distributed.parallel_state import GroupCoordinator

    if isinstance(group, GroupCoordinator):
        return group.broadcast_object(obj, src=0)
    return obj


def _next_refinement_row(eligible: list[int], measured: dict[int, bool]) -> int | None:
    """Return an unmeasured midpoint in `eligible` bracketing the widest
    Win/Loss flip so non-monotonic multi-flip curves refine every transition."""
    ordered = sorted(measured.items())
    best: list[int] = []
    for (lo_r, lo_win), (hi_r, hi_win) in zip(ordered, ordered[1:]):
        if lo_win != hi_win:
            between = [r for r in eligible if lo_r < r < hi_r and r not in measured]
            if len(between) > len(best):
                best = between
    return best[len(best) // 2] if best else None


def _next_codec_refinement_row(
    eligible: list[int], measured: dict[int, str | None]
) -> int | None:
    """Return an unmeasured midpoint bracketing the widest codec or Win/Loss
    flip so multi-crossover curves (`bf16 -> int8 -> None`) refine evenly."""
    ordered = sorted(measured.items())
    best: list[int] = []
    for (lo_r, lo_choice), (hi_r, hi_choice) in zip(ordered, ordered[1:]):
        if lo_choice != hi_choice:
            between = [r for r in eligible if lo_r < r < hi_r and r not in measured]
            if len(between) > len(best):
                best = between
    return best[len(best) // 2] if best else None


def calibrate_pcie_ipc_envelope(
    *,
    op_kind: str,
    widths_to_candidates: Mapping[int, Sequence[int]],
    dtype: torch.dtype,
    world_size: int,
    rank: int,
    device: torch.device,
    tune_group: Any,
    tune_cache: Path,
    workspace: Any | None,
    make_ipc_fn: Callable[[int, int], Callable[[], Any]],
    make_nccl_fn: Callable[[int, int], Callable[[], Any]],
    make_dma_fn: Callable[[int, int], Callable[[], Any] | None] | None = None,
    make_ipc_codec_fn: Callable[[int, int, str], Callable[[], Any] | None]
    | None = None,
    codec: str = "bf16",
    timer: TimerFn = time_cuda_op,
    baseline: str = "nccl",
    timing_mode: str | None = None,
    anchor_rows_by_width: Mapping[int, Sequence[int]] | None = None,
) -> dict[int, EnvelopeDecision]:
    """Benchmark FlashInfer PCIe IPC vs the fastest fallback per width (cached).

    When `make_dma_fn` is provided and returns a callable for `(rows, width)`,
    IPC is compared against `min(nccl, dma)` so a slower DMA path can never
    inflate IPC's winning envelope. When `codec="auto"` and `make_ipc_codec_fn`
    is provided, both `"bf16"` and `"int8"` IPC paths are timed against the
    fallback and the fastest choice per row count is recorded in
    `EnvelopeDecision.codecs`. `baseline` identifies the fallback configuration
    and keys the cache. Rank 0 checks the companion JSON next to `tune_cache`
    and broadcasts cached decisions before any GPU work so every rank either
    hits cache together or runs the exact same collective timing sequence in
    lockstep.
    """
    cache_file = envelope_cache_path(tune_cache)
    env_sig = build_env_signature(device, world_size, tune_group, workspace)
    int8_ver = (
        _resolve_fi_int8_tune_version(workspace) if codec in ("int8", "auto") else ""
    )
    width_keys: dict[int, tuple[str, dict[str, Any], list[int]]] = {}
    for width in sorted(widths_to_candidates):
        eligible = sorted({int(r) for r in widths_to_candidates[width] if int(r) > 0})
        if not eligible:
            continue
        key_fields: dict[str, Any] = {
            "schema_version": ENVELOPE_CACHE_SCHEMA_VERSION,
            "op_kind": op_kind,
            **env_sig,
            "dtype": str(dtype),
            "width": int(width),
            "capture_buckets": eligible,
            "baseline": baseline,
        }
        if timing_mode:
            key_fields["timing_mode"] = timing_mode
        if codec != "bf16":
            key_fields["codec"] = codec
            if int8_ver:
                key_fields["fi_int8_tune_version"] = int8_ver
        entry_id = make_cache_entry_id(f"{op_kind}_w{width}", key_fields)
        width_keys[width] = (entry_id, key_fields, eligible)

    if not width_keys:
        return {}

    disk_entries: dict[str, Any] = load_json_cache(cache_file) if rank == 0 else {}
    cached_raw: dict[int, dict[str, Any]] = {}
    if rank == 0:
        for width, (entry_id, _, _) in width_keys.items():
            entry = disk_entries.get(entry_id)
            if isinstance(entry, dict):
                parsed_entry = EnvelopeDecision.from_dict(entry)
                if parsed_entry is not None and (
                    codec != "auto" or bool(parsed_entry.codecs)
                ):
                    cached_raw[width] = entry
    cached_raw = broadcast_from_group_rank0(
        cached_raw, tune_group, rank, world_size=world_size
    )

    decisions: dict[int, EnvelopeDecision] = {}
    for width, raw in cached_raw.items():
        parsed = EnvelopeDecision.from_dict(raw)
        if parsed is not None:
            decisions[width] = parsed

    missing_widths = [w for w in sorted(width_keys) if w not in decisions]
    if not missing_widths:
        logger.info_once(
            "Loaded cached PCIe IPC %s envelope from %s: max_rows=%s.",
            op_kind,
            str(cache_file),
            tuple((w, decisions[w].max_winning_rows) for w in sorted(decisions)),
        )
        return decisions

    measured_new: dict[int, dict[str, Any]] = {}
    for width in missing_widths:
        entry_id, key_fields, eligible = width_keys[width]
        coarse_probes = select_probe_buckets(eligible, eligible[-1])
        if anchor_rows_by_width:
            eligible_set = set(eligible)
            extra = [
                int(r)
                for r in anchor_rows_by_width.get(width, ())
                if int(r) in eligible_set
            ]
            if extra:
                coarse_probes = tuple(sorted({*coarse_probes, *extra}))

        if codec == "auto" and make_ipc_codec_fn is not None:
            measured_choices: dict[int, str | None] = {}

            def _probe_auto_row(rows: int, w: int = width) -> str | None:
                bf16_fn = make_ipc_codec_fn(rows, w, "bf16")
                int8_fn = make_ipc_codec_fn(rows, w, "int8")
                bf16_us = timer(bf16_fn, device) if bf16_fn is not None else math.inf
                int8_us = timer(int8_fn, device) if int8_fn is not None else math.inf
                best_fallback_us = timer(make_nccl_fn(rows, w), device)
                if make_dma_fn is not None:
                    dma_fn = make_dma_fn(rows, w)
                    if dma_fn is not None:
                        best_fallback_us = min(best_fallback_us, timer(dma_fn, device))
                best_ipc_us = min(bf16_us, int8_us)
                if not math.isfinite(best_ipc_us) or best_ipc_us > best_fallback_us:
                    return None
                return "int8" if int8_us < bf16_us else "bf16"

            for rows in coarse_probes:
                measured_choices[rows] = _probe_auto_row(rows)

            for _ in range(_MAX_REFINE_STEPS * 2):
                next_row = (
                    _next_codec_refinement_row(eligible, measured_choices)
                    if rank == 0
                    else None
                )
                next_row = broadcast_from_group_rank0(
                    next_row, tune_group, rank, world_size=world_size
                )
                if next_row is None:
                    break
                measured_choices[next_row] = _probe_auto_row(next_row)

            if rank == 0:
                decision = EnvelopeDecision.from_codec_points(measured_choices.items())
                measured_new[width] = {
                    "key": key_fields,
                    **decision.to_dict(),
                }
                disk_entries[entry_id] = measured_new[width]
        else:
            measured_wins: dict[int, bool] = {}

            def _probe_row(rows: int, w: int = width) -> bool:
                if make_ipc_codec_fn is not None:
                    ipc_fn = make_ipc_codec_fn(rows, w, codec)
                    if ipc_fn is None:
                        return False
                else:
                    ipc_fn = make_ipc_fn(rows, w)
                ipc_us = timer(ipc_fn, device)
                best_fallback_us = timer(make_nccl_fn(rows, w), device)
                if make_dma_fn is not None:
                    dma_fn = make_dma_fn(rows, w)
                    if dma_fn is not None:
                        best_fallback_us = min(best_fallback_us, timer(dma_fn, device))
                return ipc_us <= best_fallback_us

            for rows in coarse_probes:
                measured_wins[rows] = _probe_row(rows)

            for _ in range(_MAX_REFINE_STEPS):
                next_row = (
                    _next_refinement_row(eligible, measured_wins) if rank == 0 else None
                )
                next_row = broadcast_from_group_rank0(
                    next_row, tune_group, rank, world_size=world_size
                )
                if next_row is None:
                    break
                measured_wins[next_row] = _probe_row(next_row)

            if rank == 0:
                decision = EnvelopeDecision.from_points(measured_wins.items())
                measured_new[width] = {
                    "key": key_fields,
                    **decision.to_dict(),
                }
                disk_entries[entry_id] = measured_new[width]

    measured_new = broadcast_from_group_rank0(
        measured_new, tune_group, rank, world_size=world_size
    )
    for width, raw in measured_new.items():
        parsed_dec = EnvelopeDecision.from_dict(raw)
        assert parsed_dec is not None
        decisions[width] = parsed_dec

    if rank == 0 and measured_new:
        try:
            save_json_cache(cache_file, disk_entries)
        except OSError as exc:
            logger.warning(
                "Failed to save PCIe IPC envelope cache %s: %s", cache_file, exc
            )

    logger.info_once(
        "Calibrated PCIe IPC %s envelope (cache=%s): max_rows=%s.",
        op_kind,
        str(cache_file),
        tuple((w, decisions[w].max_winning_rows) for w in sorted(decisions)),
    )
    return decisions


def _isolated_outlier_indices(winners: Sequence[Sequence[Any]]) -> list[int]:
    """Return interior indices whose winner differs from both equal neighbors."""
    return [
        i
        for i in range(1, len(winners) - 1)
        if winners[i - 1][1] == winners[i + 1][1] and winners[i][1] != winners[i - 1][1]
    ]


def calibrate_strategy_curve(
    *,
    op_kind: str,
    points: Sequence[int],
    candidates: Mapping[str, Callable[[int], Callable[[], Any]]],
    key_fields: Mapping[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
    tune_group: Any,
    cache_file: Path,
    timer: TimerFn = time_cuda_op,
) -> StrategyCurve[str] | None:
    """The fastest of `candidates` at each of `points`, cached in `cache_file`.

    `candidates` maps a name to the factory of its zero-argument collective at
    a point. Rank 0 reads the cache and broadcasts it, so every rank either
    hits it or times the same collectives in the same order; rank 0's winners
    are broadcast, so every rank dispatches alike.
    """
    ordered = sorted({int(p) for p in points if int(p) > 0})
    names = sorted(candidates)
    if not ordered or not names:
        return None
    key = {
        "schema_version": ENVELOPE_CACHE_SCHEMA_VERSION,
        "op_kind": op_kind,
        **key_fields,
        "candidates": names,
        "points": ordered,
    }
    entry_id = make_cache_entry_id(op_kind, key)
    disk: dict[str, Any] = load_json_cache(cache_file) if rank == 0 else {}
    entry = disk.get(entry_id)
    cached = entry.get("curve") if isinstance(entry, dict) else None
    cached = broadcast_from_group_rank0(cached, tune_group, rank, world_size=world_size)
    curve = StrategyCurve.from_list(cached, names.__contains__)
    if curve is not None:
        logger.info(
            "Loaded cached %s curve from %s: %s.", op_kind, cache_file, curve.to_list()
        )
        return curve

    trial_times: dict[int, dict[str, list[float]]] = {}
    winners: list[list[Any]] = []
    for point in ordered:
        times = {name: timer(candidates[name](point), device) for name in names}
        trial_times[point] = {name: [elapsed] for name, elapsed in times.items()}
        winners.append([point, min(names, key=times.__getitem__)])

    # Re-probe single-point interior flips in lockstep across ranks so transient
    # startup jitter does not poison a curve entry on disk.
    reprobe_indices = _isolated_outlier_indices(winners) if rank == 0 else []
    reprobe_indices = broadcast_from_group_rank0(
        reprobe_indices, tune_group, rank, world_size=world_size
    )
    for idx in reprobe_indices:
        point = ordered[idx]
        for confirm_round in range(_OUTLIER_CONFIRM_ROUNDS):
            order = list(reversed(names)) if confirm_round % 2 == 0 else names
            for name in order:
                trial_times[point][name].append(timer(candidates[name](point), device))
        medians = {
            name: float(statistics.median(trial_times[point][name])) for name in names
        }
        winners[idx][1] = min(names, key=medians.__getitem__)

    winners = broadcast_from_group_rank0(
        winners, tune_group, rank, world_size=world_size
    )
    curve = StrategyCurve.from_items((p, name) for p, name in winners)
    if rank == 0:
        disk[entry_id] = {"key": key, "curve": curve.to_list()}
        try:
            save_json_cache(cache_file, disk)
        except OSError as exc:
            logger.warning("Failed to save %s curve %s: %s", op_kind, cache_file, exc)
    logger.info(
        "Calibrated %s curve (cache=%s): %s.", op_kind, cache_file, curve.to_list()
    )
    return curve
