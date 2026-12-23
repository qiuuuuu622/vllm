# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer PCIe CUDA-IPC collectives for tensor parallelism.

This backend targets small tensor-parallel all-reduces and all-gathers on a
single PCIe-only node.  Its workspaces have a stricter lifetime and stream
contract than the existing FlashInfer MNNVL/TRT-LLM all-reduce implementation,
so they intentionally live behind separate wrappers and an opt-in environment
variable.  With `VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC` the all-reduce wrapper
also owns all-gather and reduce-scatter workspaces for the sequence-parallel
hand-offs, sized to the CUDA Graph buckets split across the ranks.
"""

import inspect
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.distributed.device_communicators.custom_all_reduce import (
    _all_ranks_true,
    _can_p2p,
)
from vllm.distributed.device_communicators.pcie_ipc_envelope import (
    EnvelopeDecision,
    TimerFn,
    calibrate_pcie_ipc_envelope,
    fi_pcie_ipc_lamport_4p4_enabled,
    make_calibration_input,
    time_cuda_op,
    time_cuda_op_cudagraph,
)
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_INT8_AR_WORLD_SIZES = (4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Pure VRAM safety caps bounding CUDA-IPC slab allocation.
# Exact FlashInfer PCIe IPC vs min(PyNccl, PcieDmaRing) crossover is calibrated
# at startup; 4 MiB covers 320-row draft all-reduces (3.125 MiB at hidden=5120,
# 3.75 MiB at hidden=6144) so they are honestly evaluated against NCCL/DMA.
_WORKSPACE_MAX_SHARD_BYTES = 2 << 20
_DCP_WORKSPACE_MAX_SHARD_BYTES = 4 << 20
_TP8_AG_WORKSPACE_MAX_SHARD_BYTES = 4 << 20
_TP8_AG_WORKSPACE_MAX_SHARD_BYTES_8MB = 8 << 20
_WORKSPACE_MAX_AR_BYTES = 4 << 20
# Under VLLM_PCIE_IPC_TP8_ALL_REDUCE_OPT=1, TP8 raises the workspace AR cap to 6 MiB so
# M=448..512 boundary-replay shapes (4.375..5.0 MiB at hidden=5120, 5.25..6.0
# MiB at hidden=6144) stay eligible for INT8 PCIe IPC hypercube instead of
# silently falling back to uncompressed BF16 PyNccl.
_TP8_WORKSPACE_MAX_AR_BYTES = 6 << 20
# Uncalibrated fallback crossover for ar_codec="auto" when no PyNccl baseline is
# available (~25 rows at hidden=5120 BF16).
_AUTO_AR_UNCALIBRATED_INT8_MIN_BYTES = 256 * 1024
# Mirror FlashInfer's TP8 policy thresholds so thinned floor-mapped
# autotune buckets never cross them.
_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES = 40 * 1024
_PCIE_IPC_TP8_LAMPORT_4P4_MAX_BYTES = 80 * 1024
_PCIE_IPC_TP8_STAGED_SCREEN_BYTES = 256 * 1024
_PCIE_IPC_TP8_STAGED_RING_ONLY_BYTES = 480 * 1024
_PCIE_IPC_TP8_STAGED_INT8_MAX_BYTES = 2 << 20


def _tp8_unstaged_max_bytes(max_ar_bytes: int | None = None) -> int:
    """Resolve TP8 UNSTAGED tuning payload ceiling with buffer-bounds clamping."""
    val = envs.VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES
    if val < 0:
        val = 0
    upper = _PCIE_IPC_TP8_STAGED_SCREEN_BYTES
    if max_ar_bytes is not None and max_ar_bytes > 0:
        upper = min(upper, int(max_ar_bytes))
    return min(val, upper)


def _apply_flashinfer_tp8_unstaged_max_bytes(limit_bytes: int) -> None:
    """Propagate TP8 UNSTAGED ceiling into FlashInfer's tuning screen."""
    try:
        from flashinfer.comm import pcie_ipc_tuning
    except Exception:
        return
    if getattr(pcie_ipc_tuning, "UNSTAGED_TP8_MAX_BYTES", None) == limit_bytes:
        return
    pcie_ipc_tuning.UNSTAGED_TP8_MAX_BYTES = int(limit_bytes)
    cached_fn = getattr(pcie_ipc_tuning, "_candidate_tactics_cached", None)
    if callable(getattr(cached_fn, "cache_clear", None)):
        cached_fn.cache_clear()


def _tp8_all_reduce_opt_enabled() -> bool:
    raw = envs.VLLM_PCIE_IPC_TP8_ALL_REDUCE_OPT
    if not raw:
        return False
    return raw not in ("0", "false", "no", "off")


def _all_reduce_workspace_max_bytes(world_size: int) -> int:
    if world_size == 8 and _tp8_all_reduce_opt_enabled():
        return _TP8_WORKSPACE_MAX_AR_BYTES
    return _WORKSPACE_MAX_AR_BYTES


def _log_spaced_anchors(max_rows: int) -> tuple[int, ...]:
    """Powers of two plus 1.5x half-steps (`1, 2, 4, 8, 12, 16, ...`) <= `max_rows`."""
    anchors: list[int] = []
    power = 1
    while power <= max_rows:
        anchors.append(power)
        if power >= 8:
            half_step = power + (power // 2)
            if half_step <= max_rows:
                anchors.append(half_step)
        power *= 2
    return tuple(anchors)


def _select_log_spaced_batches(batches: Sequence[int]) -> tuple[int, ...]:
    """Thin dense row counts to endpoints plus nearest log-spaced anchors."""
    ordered = tuple(sorted({int(b) for b in batches if b > 0}))
    if len(ordered) <= 2:
        return ordered
    lo, hi = ordered[0], ordered[-1]
    selected: set[int] = {lo, hi}
    for target in _log_spaced_anchors(hi):
        if target >= lo:
            selected.add(min(ordered, key=lambda b: (abs(b - target), b)))
    return tuple(sorted(selected))


def _select_pcie_ipc_tune_batches(
    ar_batches: Sequence[int],
    hidden_dim: int,
    dtype: torch.dtype,
    world_size: int,
    *,
    max_ar_bytes: int | None = None,
) -> tuple[int, ...]:
    """Thin dense CUDA Graph capture ladders into a log-spaced autotune ladder.

    Keeps endpoints (`ar_batches[0]`, `ar_batches[-1]`), nearest entries to
    powers-of-2 plus 1.5x half-steps (`1, 2, 4, 8, 12, 16, 24, 32, 48, ...`),
    and on TP8 preserves the first batch crossing the 256 KiB STAGED thread
    screen and 480 KiB STAGED_RING-only payload boundaries for `hidden_dim`.
    """
    ordered = tuple(sorted({int(b) for b in ar_batches if b > 0}))
    if len(ordered) <= 2:
        return ordered

    selected = set(_select_log_spaced_batches(ordered))
    if world_size == 8 and hidden_dim > 0:
        row_bytes = hidden_dim * dtype.itemsize
        thresholds = [
            _PCIE_IPC_TP8_STAGED_SCREEN_BYTES,
            _PCIE_IPC_TP8_STAGED_RING_ONLY_BYTES,
        ]
        unstaged_max = _tp8_unstaged_max_bytes(max_ar_bytes)
        if unstaged_max > 0:
            thresholds.insert(0, unstaged_max)
        if _tp8_all_reduce_opt_enabled():
            thresholds.append(_PCIE_IPC_TP8_STAGED_INT8_MAX_BYTES)
        for threshold_bytes in thresholds:
            for batch in ordered:
                if batch * row_bytes >= threshold_bytes:
                    selected.add(batch)
                    break
        if dtype == torch.bfloat16 and fi_pcie_ipc_lamport_4p4_enabled():
            lamport_lo = max(
                (
                    b
                    for b in ordered
                    if b * row_bytes <= _PCIE_IPC_TP8_LAMPORT_4P4_MAX_BYTES
                ),
                default=None,
            )
            lamport_hi = min(
                (
                    b
                    for b in ordered
                    if b * row_bytes > _PCIE_IPC_TP8_LAMPORT_4P4_MAX_BYTES
                ),
                default=None,
            )
            if lamport_lo is not None:
                selected.add(lamport_lo)
            if lamport_hi is not None:
                selected.add(lamport_hi)

    return tuple(sorted(selected))


def _all_gather_workspace_max_shard_bytes(
    *, include_dcp: bool = False, world_size: int = 0
) -> int:
    """Pure VRAM safety cap for PCIe IPC all-gather workspace allocation.

    TP8 exposes a copy-engine all-gather path (`COPY_ENGINE`) that beats NCCL
    on 1-4 MiB shards (e.g. vocab-sharded `ParallelLMHead` at M=32..128), so
    TP8 allocates up to 4 MiB per shard matching DCP.
    """
    if world_size == 8:
        import vllm.envs as envs

        if envs.VLLM_PCIE_IPC_ALL_GATHER_8MB:
            return _TP8_AG_WORKSPACE_MAX_SHARD_BYTES_8MB
    if include_dcp:
        return _DCP_WORKSPACE_MAX_SHARD_BYTES
    if world_size == 8:
        return _TP8_AG_WORKSPACE_MAX_SHARD_BYTES
    return _WORKSPACE_MAX_SHARD_BYTES


def _can_calibrate_against_pynccl(
    pynccl_comm: Any | None,
    device: torch.device,
    envelope_timer: TimerFn | None,
) -> bool:
    if pynccl_comm is None or getattr(pynccl_comm, "disabled", True):
        return False
    if envelope_timer is not None:
        return True
    return device.type == "cuda" and torch.cuda.is_available()


def _calibrate_collective_envelope(
    *,
    op_kind: str,
    widths_to_candidates: Mapping[int, Sequence[int]],
    dtype: torch.dtype,
    world_size: int,
    rank: int,
    device: torch.device,
    tune_group: ProcessGroup,
    tune_cache: Path,
    workspace: Any,
    pynccl_comm: Any,
    envelope_timer: TimerFn | None,
    dma_ring: "PcieDmaRing | None" = None,
    ar_codec: str = "bf16",
) -> dict[int, EnvelopeDecision]:
    """PCIe IPC against the best available fallback: min(NCCL, PCIe DMA ring)
    where the DMA ring is eligible, or NCCL alone otherwise."""
    max_shard_numel = max(
        (max(cands) * w for w, cands in widths_to_candidates.items() if cands),
        default=0,
    )
    if max_shard_numel <= 0:
        return {}
    bufs: dict[str, torch.Tensor] = {}

    def _get_pair(
        in_shape: tuple[int, int], out_shape: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not bufs:
            in_cap = (
                world_size * max_shard_numel
                if op_kind == "reduce_scatter"
                else max_shard_numel
            )
            out_cap = (
                world_size * max_shard_numel
                if op_kind in ("all_gather", "sp_all_gather")
                else max_shard_numel
            )
            bufs["in"] = make_calibration_input(in_cap, dtype, device, rank=rank)
            bufs["out"] = torch.empty(out_cap, dtype=dtype, device=device)
        in_n = in_shape[0] * in_shape[1]
        out_n = out_shape[0] * out_shape[1]
        return (
            bufs["in"][:in_n].view(in_shape),
            bufs["out"][:out_n].view(out_shape),
        )

    def _make_ipc(rows: int, width: int):
        if op_kind == "all_reduce":
            inp, out = _get_pair((rows, width), (rows, width))
            return lambda: workspace.all_reduce(inp, out=out)
        if op_kind == "reduce_scatter":
            inp, out = _get_pair((world_size * rows, width), (rows, width))
            return lambda: workspace.reduce_scatter(inp, out=out)
        inp, out = _get_pair((rows, width), (world_size * rows, width))
        return lambda: workspace.all_gather(inp, out=out)

    effective_codec = ar_codec if op_kind == "all_reduce" else "bf16"

    def _make_ipc_codec(rows: int, width: int, codec: str):
        inp, out = _get_pair((rows, width), (rows, width))
        if not workspace.supports(inp, codec=codec):
            return None
        return lambda: workspace.all_reduce(inp, out=out, codec=codec)

    router = PcieCollectiveRouter(world_size, dma_ring)
    ar_min = getattr(dma_ring, "all_reduce_min_bytes", 0)
    ar_dma_active = (
        op_kind == "all_reduce"
        and dma_ring is not None
        and not getattr(dma_ring, "disabled", False)
        and isinstance(ar_min, int)
        and not isinstance(ar_min, bool)
        and ar_min > 0
    )
    sharded_min = getattr(dma_ring, "sharded_min_bytes", 0)
    sharded_dma_active = (
        op_kind != "all_reduce"
        and dma_ring is not None
        and not getattr(dma_ring, "disabled", False)
        and isinstance(sharded_min, int)
        and not isinstance(sharded_min, bool)
        and sharded_min > 0
    )

    def _make_nccl(rows: int, width: int):
        if op_kind == "all_reduce":
            inp, out = _get_pair((rows, width), (rows, width))
            return lambda: pynccl_comm.all_reduce(inp, out)
        if op_kind == "reduce_scatter":
            inp, out = _get_pair((world_size * rows, width), (rows, width))
            return lambda: pynccl_comm.reduce_scatter(out, inp)
        inp, out = _get_pair((rows, width), (world_size * rows, width))
        return lambda: pynccl_comm.all_gather(out, inp)

    dma_active = ar_dma_active or sharded_dma_active

    def _make_dma(rows: int, width: int):
        if dma_ring is None:
            return None
        if op_kind == "all_reduce":
            inp, out = _get_pair((rows, width), (rows, width))
            if ar_dma_active and router.use_dma_all_reduce(
                inp, TransportContext.SM_FREE
            ):
                return lambda: dma_ring.all_reduce(inp, out=out, use_eager_replay=False)
            return None
        if op_kind == "reduce_scatter":
            inp, out = _get_pair((world_size * rows, width), (rows, width))
            if sharded_dma_active and router.use_dma(
                inp, inp.numel(), "reduce_scatter", TransportContext.SM_FREE
            ):
                return lambda: dma_ring.reduce_scatter(inp, out=out)
            return None
        inp, out = _get_pair((rows, width), (world_size * rows, width))
        if sharded_dma_active and router.use_dma(
            inp, out.numel(), "all_gather", TransportContext.SM_FREE
        ):
            return lambda: dma_ring.all_gather(inp, out=out)
        return None

    sharded_cg_calib = bool(envs.VLLM_PCIE_DMA_SHARDED_CG_CALIB)
    use_cudagraph = (
        op_kind == "all_reduce"
        or (
            op_kind in ("all_gather", "sp_all_gather")
            and (not sharded_dma_active or sharded_cg_calib)
        )
        or (op_kind == "reduce_scatter" and sharded_dma_active and sharded_cg_calib)
    ) and envelope_timer is None
    baseline = (
        f"min(nccl,{dma_ring.dispatch_signature()})"
        if dma_active and dma_ring is not None
        else "nccl"
    )
    timing_mode = (
        "cudagraph"
        if (use_cudagraph or envelope_timer is time_cuda_op_cudagraph)
        else None
    )

    try:
        with ExitStack() as stack:
            timer: TimerFn
            if envelope_timer is not None:
                timer = envelope_timer
            elif use_cudagraph:
                capture_stream: torch.cuda.Stream | None = None
                if device.type == "cuda" and torch.cuda.is_available():
                    curr = torch.cuda.current_stream(device)
                    if curr == torch.cuda.default_stream(device):
                        capture_stream = torch.cuda.Stream(device=device)
                        capture_stream.wait_stream(curr)
                    else:
                        capture_stream = curr
                    stack.enter_context(torch.cuda.stream(capture_stream))
                    if workspace is not None and callable(
                        getattr(workspace, "rebind_stream", None)
                    ):
                        stack.enter_context(_rebind_around(device, [workspace]))

                def _cg_timer(
                    fn: Callable[[], Any],
                    dev: torch.device,
                    _stream: torch.cuda.Stream | None = capture_stream,
                ) -> float:
                    if _stream is None:
                        return time_cuda_op_cudagraph(fn, dev)
                    return time_cuda_op_cudagraph(fn, dev, capture_stream=_stream)

                timer = _cg_timer
            else:
                timer = time_cuda_op

            anchor_rows_by_width: dict[int, tuple[int, ...]] | None = None
            if (
                op_kind == "all_reduce"
                and world_size == 8
                and dtype == torch.bfloat16
                and fi_pcie_ipc_lamport_4p4_enabled()
            ):
                anchors: dict[int, tuple[int, ...]] = {}
                for width, cands in widths_to_candidates.items():
                    row_bytes = int(width) * dtype.itemsize
                    if row_bytes <= 0:
                        continue
                    cap_rows = _PCIE_IPC_TP8_LAMPORT_4P4_MAX_BYTES // row_bytes
                    valid = sorted({int(r) for r in cands if int(r) > 0})
                    width_anchors = [
                        r
                        for r in (
                            max((r for r in valid if r <= cap_rows), default=None),
                            min((r for r in valid if r > cap_rows), default=None),
                        )
                        if r is not None
                    ]
                    if width_anchors:
                        anchors[int(width)] = tuple(width_anchors)
                if anchors:
                    anchor_rows_by_width = anchors

            return calibrate_pcie_ipc_envelope(
                op_kind=op_kind,
                widths_to_candidates=widths_to_candidates,
                dtype=dtype,
                world_size=world_size,
                rank=rank,
                device=device,
                tune_group=tune_group,
                tune_cache=tune_cache,
                workspace=workspace,
                make_ipc_fn=_make_ipc,
                make_nccl_fn=_make_nccl,
                make_dma_fn=_make_dma if dma_active else None,
                make_ipc_codec_fn=_make_ipc_codec
                if effective_codec != "bf16"
                else None,
                codec=effective_codec,
                timer=timer,
                baseline=baseline,
                timing_mode=timing_mode,
                anchor_rows_by_width=anchor_rows_by_width,
            )
    finally:
        bufs.clear()


def _stream_compatible(workspace: Any, device: torch.device) -> bool:
    """Return False when `workspace` is bound to a different CUDA stream.

    Shared workspaces (e.g. TP workspaces shared with `tpc`) must not execute
    on an auxiliary overlap stream when already bound to the primary stream.
    """
    bound = getattr(workspace, "_stream", None)
    if not isinstance(bound, torch.cuda.Stream) or device.type != "cuda":
        return True
    if torch.cuda.is_current_stream_capturing():
        return True
    return bool(torch.cuda.current_stream(device) == bound)


def _valid_output_buffer(inp: torch.Tensor, out: torch.Tensor, world_size: int) -> bool:
    """Whether `out` is a valid non-overlapping 16-byte-aligned gather buffer."""
    if (
        not out.is_cuda
        or not out.is_contiguous()
        or out.dtype != inp.dtype
        or out.device != inp.device
        or out.shape != (inp.shape[0] * world_size, inp.shape[1])
        or out.data_ptr() % 16 != 0
    ):
        return False
    in_begin = inp.data_ptr()
    in_end = in_begin + inp.numel() * inp.element_size()
    out_begin = out.data_ptr()
    out_end = out_begin + out.numel() * out.element_size()
    return max(in_begin, out_begin) >= min(in_end, out_end)


def _valid_rs_output_buffer(
    inp: torch.Tensor, out: torch.Tensor, world_size: int
) -> bool:
    """Whether `out` is a valid non-overlapping 16-byte-aligned RS output."""
    if (
        not out.is_cuda
        or not out.is_contiguous()
        or out.dtype != inp.dtype
        or out.device != inp.device
        or inp.shape[0] % world_size != 0
        or out.shape != (inp.shape[0] // world_size, inp.shape[1])
        or out.data_ptr() % 16 != 0
    ):
        return False
    in_begin = inp.data_ptr()
    in_end = in_begin + inp.numel() * inp.element_size()
    out_begin = out.data_ptr()
    out_end = out_begin + out.numel() * out.element_size()
    return max(in_begin, out_begin) >= min(in_end, out_end)


def _convert_width_to_dtype(
    width: int, elem_dtype: torch.dtype | None, target_dtype: torch.dtype | None
) -> int | None:
    """Convert a row width in `elem_dtype` elements into `target_dtype` units."""
    width = int(width)
    if width <= 0:
        return None
    if (
        elem_dtype is not None
        and target_dtype is not None
        and elem_dtype != target_dtype
    ):
        row_bytes = width * elem_dtype.itemsize
        if row_bytes % target_dtype.itemsize:
            return None
        return row_bytes // target_dtype.itemsize
    return width


def _collect_width_specs(
    specs: Iterable[int | tuple[int, torch.dtype]],
    target_dtype: torch.dtype | None,
    *,
    exact_dtype: bool = False,
) -> set[int]:
    """Normalize `int` or `(width, elem_dtype)` specs into `target_dtype` widths."""
    widths: set[int] = set()
    for spec in specs:
        if isinstance(spec, tuple):
            raw_width, elem_dtype = spec
        else:
            raw_width, elem_dtype = spec, None
        if (
            exact_dtype
            and elem_dtype is not None
            and target_dtype is not None
            and elem_dtype != target_dtype
        ):
            continue
        converted = _convert_width_to_dtype(raw_width, elem_dtype, target_dtype)
        if converted is not None:
            widths.add(converted)
    return widths


try:
    import flashinfer.comm as flashinfer_comm

    _pcie_ipc_available = hasattr(flashinfer_comm, "PcieIpcAllReduceWorkspace")
    _pcie_ipc_ag_rs_available = hasattr(
        flashinfer_comm, "PcieIpcAllGatherWorkspace"
    ) and hasattr(flashinfer_comm, "PcieIpcReduceScatterWorkspace")
except ImportError:
    flashinfer_comm = None  # type: ignore[assignment]
    _pcie_ipc_available = False
    _pcie_ipc_ag_rs_available = False


def _normalize_ar_codec(requested: str | None = None) -> str:
    if requested is None:
        return "bf16"
    if not isinstance(requested, str):
        raise ValueError(
            f"PCIe IPC all-reduce codec must be a string, got {requested!r}."
        )
    normalized = requested.strip().lower()
    if normalized in ("", "bf16", "native"):
        return "bf16"
    if normalized in ("int8", "auto"):
        return normalized
    raise ValueError(
        f"Unsupported PCIe IPC all-reduce codec {requested!r}; "
        "expected one of 'bf16' (or 'native'), 'int8', 'auto'."
    )


_POST_COLLAPSE_MXFP8_SUPPORT: weakref.WeakKeyDictionary[Any, dict[str, bool]] = (
    weakref.WeakKeyDictionary()
)


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _callable_accepts_codec_kwarg(fn: Any) -> bool:
    return _callable_accepts_kwarg(fn, "codec")


def _workspace_supports_post_collapse_mxfp8(workspace: Any, method_name: str) -> bool:
    """Whether `workspace` (FI!28+) accepts `mxfp8_mode` / `mxfp8_pad_rows` /
    `mxfp8_out` on `supports_all_reduce_post_collapse` and `method_name`."""
    cached_map: dict[str, bool] | None = None
    with suppress(TypeError):
        cached_map = _POST_COLLAPSE_MXFP8_SUPPORT.get(workspace)
        if cached_map is not None and method_name in cached_map:
            return cached_map[method_name]
    supports_fn = getattr(workspace, "supports_all_reduce_post_collapse", None)
    op_fn = getattr(workspace, method_name, None)
    supported = (
        callable(supports_fn)
        and callable(op_fn)
        and _callable_accepts_kwarg(supports_fn, "mxfp8_mode")
        and _callable_accepts_kwarg(op_fn, "mxfp8_mode")
        and _callable_accepts_kwarg(op_fn, "mxfp8_pad_rows")
        and _callable_accepts_kwarg(op_fn, "mxfp8_out")
    )
    with suppress(TypeError):
        if cached_map is None:
            cached_map = {}
            _POST_COLLAPSE_MXFP8_SUPPORT[workspace] = cached_map
        cached_map[method_name] = supported
    return supported


def _ar_workspace_supports_int8() -> bool:
    ws_cls = getattr(flashinfer_comm, "PcieIpcAllReduceWorkspace", None)
    if ws_cls is None:
        return False
    supported = getattr(ws_cls, "SUPPORTED_CODECS", ())
    if isinstance(supported, (tuple, list, set, frozenset)) and "int8" in supported:
        return True
    try:
        return "codec" in inspect.signature(ws_cls).parameters
    except (TypeError, ValueError):
        return False


def _resolve_ar_codec(requested: str | None, world_size: int) -> str:
    import vllm.envs as envs

    codec = _normalize_ar_codec(requested)
    if codec == "bf16":
        return "bf16"
    if envs.VLLM_BATCH_INVARIANT:
        logger.warning_once(
            "PCIe IPC all-reduce codec=%r is disabled under "
            "VLLM_BATCH_INVARIANT; using native bf16 precision.",
            codec,
        )
        return "bf16"
    if world_size not in _INT8_AR_WORLD_SIZES:
        logger.warning_once(
            "PCIe IPC all-reduce codec=%r requires world_size in %s "
            "(got TP%d); using native bf16 precision.",
            codec,
            _INT8_AR_WORLD_SIZES,
            world_size,
        )
        return "bf16"
    if not _ar_workspace_supports_int8():
        logger.warning_once(
            "PCIe IPC all-reduce codec=%r was requested, but this FlashInfer "
            "build does not provide INT8 PCIe IPC all-reduce; using native "
            "bf16 precision.",
            codec,
        )
        return "bf16"
    return codec


def _resolve_rs_codec(requested: str | None = None) -> str:
    import vllm.envs as envs

    codec = (requested or "bf16").strip().lower()
    if codec == "int8" and envs.VLLM_BATCH_INVARIANT:
        logger.warning_once(
            "KernelConfig.pcie_ipc_rs_codec='int8' is disabled under "
            "VLLM_BATCH_INVARIANT; using native precision for PCIe IPC "
            "reduce-scatter."
        )
        return "bf16"
    return codec


def _rs_workspace_supports_int8() -> bool:
    ws_cls = getattr(flashinfer_comm, "PcieIpcReduceScatterWorkspace", None)
    if ws_cls is None:
        return False
    supported = getattr(ws_cls, "SUPPORTED_CODECS", ())
    if isinstance(supported, (tuple, list, set, frozenset)) and "int8" in supported:
        return True
    try:
        return "codec" in inspect.signature(ws_cls).parameters
    except (TypeError, ValueError):
        return False


def _eligible(
    collective: str,
    env_var: str,
    available: bool,
    rank: int,
    world_size: int,
    tune_group: ProcessGroup,
) -> bool:
    """Whether this FlashInfer build, platform and TP group can run the
    PCIe IPC `collective` at all."""
    if not available:
        logger.warning_once(
            "FlashInfer PCIe IPC %s was requested but this FlashInfer build "
            "does not provide it; falling back to another backend.",
            collective,
        )
        return False
    if not current_platform.is_cuda():
        logger.warning_once(
            "FlashInfer PCIe IPC %s requires the CUDA platform.", collective
        )
        return False
    if world_size not in _SUPPORTED_WORLD_SIZES:
        logger.warning_once(
            "FlashInfer PCIe IPC %s does not support world_size=%d; "
            "supported sizes are %s.",
            collective,
            world_size,
            _SUPPORTED_WORLD_SIZES,
        )
        return False
    if not all(in_the_same_node_as(tune_group, source_rank=0)):
        logger.warning_once(
            "FlashInfer PCIe IPC %s requires every rank in the TP group to be "
            "on one node.",
            collective,
        )
        return False
    # The IPC workspace maps every peer's buffer, so all ranks need P2P.
    # Agreed across ranks so every rank raises, rather than some ranks
    # failing later inside the workspace with a CUDART error.
    if not _all_ranks_true(tune_group, _can_p2p(rank, world_size)):
        raise ValueError(
            f"{env_var}=1 requires CUDA peer access between all {world_size} TP "
            f"ranks, which this platform does not provide. Unset {env_var} to "
            f"use another {collective} backend."
        )
    return True


@contextmanager
def _rebind_around(device: torch.device, workspaces: list[Any]):
    """Move single-stream workspaces to and from the capture stream.

    The caller orders graph capture against normal execution. A device sync
    makes that assertion explicit before relaxing FlashInfer's single-stream
    guard. Captured launches themselves are exempt from the guard, while
    capture warmups execute and bind to the capture stream.
    """
    if not workspaces:
        yield
        return
    torch.accelerator.synchronize(device)
    for workspace in workspaces:
        workspace.rebind_stream()
    try:
        yield
    finally:
        torch.accelerator.synchronize(device)
        for workspace in workspaces:
            workspace.rebind_stream()


class FlashInferPcieIpcAllReduce:
    """vLLM lifecycle wrapper for FlashInfer's PCIe IPC all-reduce."""

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
        all_gather_reduce_scatter: bool = False,
        ar_codec: str | None = None,
        rs_codec: str = "bf16",
        *,
        ag_rs_only: bool = False,
        env_var: str = "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
    ) -> None:
        self.disabled = True
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.ag_rs_requested = all_gather_reduce_scatter
        self.ag_rs_only = ag_rs_only
        self.ag_workspace: Any | None = None
        self.rs_workspace: Any | None = None
        self.hidden_dim = 0
        self.widths: frozenset[int] = frozenset()
        self._prepared_shapes: set[tuple[int, int]] = set()
        self.ar_envelope: dict[int, EnvelopeDecision] = {}
        self.ar_max_rows: dict[int, int] = {}
        self._requested_ar_codec: str | None = (
            _normalize_ar_codec(ar_codec) if ar_codec is not None else None
        )
        self.ar_codec: str = "bf16"
        self.sp_ag_envelope: EnvelopeDecision | None = None
        self.sp_ag_max_rows = 0
        self.rs_widths: frozenset[int] = frozenset()
        self.rs_envelope: dict[int, EnvelopeDecision] = {}
        self.rs_max_rows: dict[int, int] = {}
        self._requested_rs_codec: str = rs_codec
        self.rs_codec: str = "bf16"
        self.dtype: torch.dtype | None = None
        self._moe_codec_kwarg_cache: tuple[Any, bool] | None = None
        # Setup is deferred until kernel_warmup, where the model hidden size and
        # exact CUDA Graph buckets are known. Until then dispatch falls through.
        self.disabled = not _eligible(
            "reduce-scatter" if ag_rs_only else "all-reduce",
            env_var,
            _pcie_ipc_ag_rs_available if ag_rs_only else _pcie_ipc_available,
            self.rank,
            self.world_size,
            tune_group,
        )

    @property
    def initialized(self) -> bool:
        return not self.disabled and bool(self._workspaces())

    def setup_reduce_scatter_only(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path,
        rs_widths: Iterable[int] = (),
        pynccl_comm: Any | None = None,
        envelope_timer: TimerFn | None = None,
        dma_ring: "PcieDmaRing | None" = None,
    ) -> None:
        """Allocate and calibrate ONLY the PCIe IPC reduce-scatter workspace
        (used on TP=1 DP groups so no unused all-reduce slab is allocated)."""
        if self.disabled or self.rs_workspace is not None:
            return
        if dtype not in _SUPPORTED_DTYPES:
            self.disabled = True
            return
        batches = tuple(sorted({int(size) for size in capture_sizes if size > 0}))
        if not batches:
            self.disabled = True
            return
        self.hidden_dim = int(hidden_dim)
        self.dtype = dtype
        widths_tuple = tuple(sorted({self.hidden_dim, *(int(w) for w in rs_widths)}))
        self._setup_all_gather_reduce_scatter(
            batches,
            tune_cache,
            rs_widths=widths_tuple,
            pynccl_comm=pynccl_comm,
            envelope_timer=envelope_timer,
            dma_ring=dma_ring,
        )

    def setup(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path,
        widths: Iterable[int] = (),
        rs_widths: Iterable[int] = (),
        max_ar_bytes: int | None = None,
        pynccl_comm: Any | None = None,
        envelope_timer: TimerFn | None = None,
        dma_ring: "PcieDmaRing | None" = None,
    ) -> None:
        """Allocate, tune, prepare, and calibrate the graph-capture shapes."""
        if self.disabled or self.workspace is not None:
            return
        if dtype not in _SUPPORTED_DTYPES:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce does not support dtype=%s; "
                "falling back to another all-reduce backend.",
                dtype,
            )
            self.disabled = True
            return

        batches = tuple(sorted({int(size) for size in capture_sizes if size > 0}))
        if not batches:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce has no CUDA Graph capture sizes "
                "to prepare; falling back to another all-reduce backend."
            )
            self.disabled = True
            return

        self.hidden_dim = int(hidden_dim)
        self.dtype = dtype
        ar_cap_bytes = (
            _all_reduce_workspace_max_bytes(self.world_size)
            if max_ar_bytes is None
            else int(max_ar_bytes)
        )
        ar_cap_numel = ar_cap_bytes // dtype.itemsize
        ar_batches = tuple(b for b in batches if b * self.hidden_dim <= ar_cap_numel)
        if not ar_batches:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce capture sizes exceed workspace "
                "cap (%d bytes) for hidden_dim=%d; falling back to NCCL.",
                ar_cap_bytes,
                self.hidden_dim,
            )
            self.disabled = True
            return

        max_numel = ar_batches[-1] * self.hidden_dim
        shapes = [
            (batch, width)
            for width in sorted({self.hidden_dim, *(int(w) for w in widths)})
            for batch in ar_batches
            if batch * width <= max_numel
        ]
        self.widths = frozenset(width for _, width in shapes)
        widths_to_batches: dict[int, list[int]] = {}
        for batch, width in shapes:
            widths_to_batches.setdefault(width, []).append(batch)
        tune_batches = _select_pcie_ipc_tune_batches(
            ar_batches,
            self.hidden_dim,
            dtype,
            self.world_size,
            max_ar_bytes=ar_cap_bytes,
        )
        effective_tune_cache = tune_cache
        if self.world_size == 8:
            unstaged_max = _tp8_unstaged_max_bytes(ar_cap_bytes)
            _apply_flashinfer_tp8_unstaged_max_bytes(unstaged_max)
            if unstaged_max != _PCIE_IPC_TP8_UNSTAGED_MAX_BYTES:
                effective_tune_cache = tune_cache.with_name(
                    f"{tune_cache.stem}_unstaged{unstaged_max}{tune_cache.suffix}"
                )
        ar_codec = _resolve_ar_codec(
            getattr(self, "_requested_ar_codec", None), self.world_size
        )
        self.ar_codec = ar_codec
        ws_kwargs: dict[str, Any] = {
            "group": self.group,
            "max_numel": max_numel,
            "dtype": dtype,
            "tune_batches": tune_batches,
            "tune_cache": str(effective_tune_cache),
        }
        if ar_codec == "int8":
            ws_kwargs["codec"] = "int8"
        workspace: Any = flashinfer_comm.PcieIpcAllReduceWorkspace(**ws_kwargs)
        self.workspace = workspace

        # tune() reuses a complete persisted cache and profiles only cache
        # misses. It is deliberately mandatory: FlashInfer's seed policy was
        # substantially slower than NCCL for the target TP4 decode workload.
        # Under ar_codec="auto", both BF16 and INT8 share this single workspace
        # (zero extra IPC slab VRAM) and are pre-tuned + prepared here so zero
        # JIT or collective resolution occurs during CUDA Graph capture.
        sorted_widths = sorted(self.widths)
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        if ar_codec == "bf16":
            workspace.tune(
                sorted_widths,
                dtype=dtype,
                tune_group=self.tune_group,
            )
            workspace.prepare(shapes, dtype=dtype)
        elif ar_codec == "int8":
            workspace.tune(
                sorted_widths,
                dtype=dtype,
                tune_group=self.tune_group,
                codec="int8",
            )
            # `all_reduce_moe` always resolves BF16 STAGED launch configs even
            # on an INT8 workspace; prepare both codecs up front (zero extra
            # IPC slab VRAM) so CUDA Graph capture never hits an unresolved
            # BF16 entry.
            workspace.prepare(shapes, dtype=dtype, codec="bf16")
            workspace.prepare(shapes, dtype=dtype, codec="int8")
        else:
            workspace.tune(
                sorted_widths,
                dtype=dtype,
                tune_group=self.tune_group,
                codec="bf16",
            )
            workspace.tune(
                sorted_widths,
                dtype=dtype,
                tune_group=self.tune_group,
                codec="int8",
            )
            workspace.prepare(shapes, dtype=dtype, codec="bf16")
            workspace.prepare(shapes, dtype=dtype, codec="int8")
        self._prepared_shapes = set(shapes)
        self.ar_envelope = {}
        self.ar_max_rows = {w: max(bs) for w, bs in widths_to_batches.items()}
        if _can_calibrate_against_pynccl(pynccl_comm, self.device, envelope_timer):
            self.ar_envelope = _calibrate_collective_envelope(
                op_kind="all_reduce",
                widths_to_candidates=widths_to_batches,
                dtype=dtype,
                world_size=self.world_size,
                rank=self.rank,
                device=self.device,
                tune_group=self.tune_group,
                tune_cache=effective_tune_cache,
                workspace=workspace,
                pynccl_comm=pynccl_comm,
                envelope_timer=envelope_timer,
                dma_ring=dma_ring,
                ar_codec=ar_codec,
            )
            self.ar_max_rows = {
                w: dec.max_winning_rows for w, dec in self.ar_envelope.items()
            }
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        extra_rs_widths = tuple(int(w) for w in rs_widths)
        if self.ag_rs_requested or extra_rs_widths:
            self._setup_all_gather_reduce_scatter(
                batches,
                tune_cache,
                rs_widths=extra_rs_widths,
                pynccl_comm=pynccl_comm,
                envelope_timer=envelope_timer,
                dma_ring=dma_ring,
            )
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-reduce for TP%d, widths=%s, "
            "dtype=%s, ar_codec=%s, ar_max_rows=%s.",
            self.world_size,
            tuple(sorted_widths),
            dtype,
            self.ar_codec,
            tuple(self.ar_max_rows.get(w, 0) for w in sorted_widths),
        )

    def _setup_all_gather_reduce_scatter(
        self,
        batches: Sequence[int],
        tune_cache: Path,
        *,
        rs_widths: Sequence[int] = (),
        pynccl_comm: Any | None = None,
        envelope_timer: TimerFn | None = None,
        dma_ring: "PcieDmaRing | None" = None,
    ) -> None:
        """Workspaces for sequence-parallel and shared-DCP AG/RS hand-offs.

        A sequence-parallel step of `batch` tokens moves
        `cdiv(batch, world_size)` rows per rank. Extra `rs_widths` (such as
        shared-DCP MLA head outputs) allocate up to `_WORKSPACE_MAX_SHARD_BYTES`
        per rank-local output shard and calibrate the winning envelope against
        PyNccl at startup.
        """
        if not _pcie_ipc_ag_rs_available:
            logger.warning_once(
                "FlashInfer PCIe IPC all-gather/reduce-scatter was requested but "
                "this FlashInfer build does not provide them; using NCCL."
            )
            return
        assert self.dtype is not None
        sp_rows = tuple(sorted({cdiv(batch, self.world_size) for batch in batches}))
        shard_cap_numel = _WORKSPACE_MAX_SHARD_BYTES // self.dtype.itemsize
        can_cal = _can_calibrate_against_pynccl(
            pynccl_comm, self.device, envelope_timer
        )
        self.sp_ag_envelope = None
        self.sp_ag_max_rows = 0
        if self.ag_rs_requested:
            sp_ag_max = min(sp_rows[-1], shard_cap_numel // self.hidden_dim)
            if sp_ag_max >= 1:
                sp_ag_rows = tuple(r for r in sp_rows if r <= sp_ag_max) or (sp_ag_max,)
                sp_ag_tune_batches = _select_log_spaced_batches(sp_ag_rows)
                ag_cache_path = tune_cache.with_name(
                    tune_cache.name.replace("allreduce", "allgather")
                )
                ag_cache = str(ag_cache_path)
                ag_ws = flashinfer_comm.PcieIpcAllGatherWorkspace(
                    group=self.group,
                    max_numel=sp_ag_max * self.hidden_dim,
                    dtype=self.dtype,
                    tune_batches=sp_ag_tune_batches,
                    tune_cache=ag_cache,
                )
                self.ag_workspace = ag_ws
                torch.accelerator.synchronize(self.device)
                ag_ws.rebind_stream()
                ag_ws.tune([self.hidden_dim], cache=ag_cache)
                self.sp_ag_max_rows = sp_ag_max
                if can_cal:
                    envelopes = _calibrate_collective_envelope(
                        op_kind="sp_all_gather",
                        widths_to_candidates={self.hidden_dim: sp_ag_rows},
                        dtype=self.dtype,
                        world_size=self.world_size,
                        rank=self.rank,
                        device=self.device,
                        tune_group=self.tune_group,
                        tune_cache=ag_cache_path,
                        workspace=ag_ws,
                        pynccl_comm=pynccl_comm,
                        envelope_timer=envelope_timer,
                        dma_ring=dma_ring,
                    )
                    dec = envelopes.get(self.hidden_dim)
                    if dec is not None:
                        self.sp_ag_envelope = dec
                        self.sp_ag_max_rows = dec.max_winning_rows
                torch.accelerator.synchronize(self.device)
                ag_ws.rebind_stream()

        extra_rs = sorted(
            {
                int(w)
                for w in rs_widths
                if int(w) > 0 and int(w) * self.dtype.itemsize % 16 == 0
            }
        )
        rs_cap_rows: dict[int, int] = {}
        if self.ag_rs_requested:
            sp_rs_max = min(sp_rows[-1], shard_cap_numel // self.hidden_dim)
            if sp_rs_max >= 1:
                rs_cap_rows[self.hidden_dim] = sp_rs_max
        for width in extra_rs:
            rows_for_width = min(batches[-1], shard_cap_numel // width)
            if rows_for_width >= 1:
                rs_cap_rows[width] = max(rs_cap_rows.get(width, 0), rows_for_width)
        self.rs_codec = "bf16"
        if rs_cap_rows:
            rs_widths_sorted = sorted(rs_cap_rows)
            rs_max_numel = max(rows * w for w, rows in rs_cap_rows.items())
            rs_graph_batches: list[int] = []
            if extra_rs:
                rs_graph_batches = sorted(
                    {*batches, *(sp_rows if self.ag_rs_requested else ())}
                )
                rs_tune_batches = _tune_batches(
                    max(rs_cap_rows.values()), rs_graph_batches
                )
            else:
                sp_rs_limit = rs_cap_rows[self.hidden_dim]
                sp_rs_rows = tuple(r for r in sp_rows if r <= sp_rs_limit) or (
                    sp_rs_limit,
                )
                rs_tune_batches = _select_log_spaced_batches(sp_rs_rows)
            rs_codec = _resolve_rs_codec(getattr(self, "_requested_rs_codec", "bf16"))
            if rs_codec == "int8":
                if self.world_size != 8 or self.dtype != torch.bfloat16:
                    logger.warning_once(
                        "KernelConfig.pcie_ipc_rs_codec='int8' requires TP8 "
                        "bfloat16 (got TP%d %s); using native precision for "
                        "PCIe IPC reduce-scatter.",
                        self.world_size,
                        self.dtype,
                    )
                    rs_codec = "bf16"
                elif not _rs_workspace_supports_int8():
                    logger.warning_once(
                        "KernelConfig.pcie_ipc_rs_codec='int8' was requested, "
                        "but this FlashInfer build does not provide INT8 PCIe "
                        "IPC reduce-scatter; using native precision."
                    )
                    rs_codec = "bf16"
            rs_cache_stem = (
                "reducescatter_int8" if rs_codec == "int8" else "reducescatter"
            )
            rs_cache_path = tune_cache.with_name(
                tune_cache.name.replace("allreduce", rs_cache_stem)
            )
            rs_cache = str(rs_cache_path)
            rs_kwargs: dict[str, Any] = {
                "group": self.group,
                "max_numel": rs_max_numel,
                "dtype": self.dtype,
                "tune_batches": rs_tune_batches,
                "tune_cache": rs_cache,
            }
            if rs_codec == "int8":
                rs_kwargs["codec"] = "int8"
            rs_ws = flashinfer_comm.PcieIpcReduceScatterWorkspace(**rs_kwargs)
            if self.world_size == 8 and not getattr(rs_ws, "ordered_4plus4", True):
                logger.warning_once(
                    "FlashInfer PCIe IPC reduce-scatter requires ordered 4+4 "
                    "topology at world_size=8; using NCCL for reduce-scatter."
                )
                rs_ws.destroy()
            else:
                self.rs_workspace = rs_ws
                self.rs_codec = (
                    "int8"
                    if rs_codec == "int8" and getattr(rs_ws, "int8_enabled", True)
                    else "bf16"
                )
                torch.accelerator.synchronize(self.device)
                rs_ws.rebind_stream()
                rs_ws.tune(rs_widths_sorted, cache=rs_cache)
                self.rs_widths = frozenset(rs_widths_sorted)
                self.rs_envelope = {}
                self.rs_max_rows = dict(rs_cap_rows)
                if can_cal:
                    rs_cal_rows = (
                        tuple(sorted({*rs_tune_batches, *rs_graph_batches}))
                        if extra_rs
                        else ()
                    )
                    rs_candidates = {
                        w: (
                            [r for r in sp_rows if r <= cap] or [cap]
                            if w == self.hidden_dim and w not in extra_rs
                            else [r for r in rs_cal_rows if r <= cap] or [cap]
                        )
                        for w, cap in rs_cap_rows.items()
                    }
                    self.rs_envelope = _calibrate_collective_envelope(
                        op_kind="reduce_scatter",
                        widths_to_candidates=rs_candidates,
                        dtype=self.dtype,
                        world_size=self.world_size,
                        rank=self.rank,
                        device=self.device,
                        tune_group=self.tune_group,
                        tune_cache=rs_cache_path,
                        workspace=rs_ws,
                        pynccl_comm=pynccl_comm,
                        envelope_timer=envelope_timer,
                        dma_ring=dma_ring,
                    )
                    self.rs_max_rows = {
                        w: dec.max_winning_rows for w, dec in self.rs_envelope.items()
                    }
                torch.accelerator.synchronize(self.device)
                rs_ws.rebind_stream()

        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-gather/reduce-scatter for TP%d, "
            "sp_ag_max_rows=%d, rs_codec=%s, rs_widths=%s, rs_max_rows=%s.",
            self.world_size,
            self.sp_ag_max_rows if self.ag_workspace is not None else 0,
            self.rs_codec,
            tuple(sorted(self.rs_widths)),
            tuple(self.rs_max_rows.get(w, 0) for w in sorted(self.rs_widths)),
        )

    def _accepts(self, inp: torch.Tensor) -> bool:
        return bool(
            not self.disabled
            and inp.is_cuda
            and inp.is_contiguous()
            and inp.dim() == 2
            and inp.shape[1] == self.hidden_dim
            and inp.dtype == self.dtype
        )

    def should_use_all_gather(
        self,
        inp: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        context: TransportContext | None = None,
    ) -> bool:
        workspace = self.ag_workspace
        if (
            workspace is None
            or not _stream_compatible(workspace, self.device)
            or (
                (TransportContext.current() if context is None else context)
                is TransportContext.SM_CONTENDED_DBO
            )
            or not self._accepts(inp)
            or inp.shape[0] <= 0
            or inp.data_ptr() % 16 != 0
            or (out is not None and not _valid_output_buffer(inp, out, self.world_size))
        ):
            return False
        sp_env = getattr(self, "sp_ag_envelope", None)
        if sp_env is not None:
            if not sp_env.allows(inp.shape[0]):
                return False
        else:
            sp_max = getattr(self, "sp_ag_max_rows", 0)
            if sp_max > 0 and inp.shape[0] > sp_max:
                return False
        return bool(workspace.supports(inp))

    def all_gather(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self.ag_workspace is not None
        if out is None:
            return self.ag_workspace.all_gather(inp)
        return self.ag_workspace.all_gather(inp, out=out)

    def should_use_reduce_scatter(
        self, inp: torch.Tensor, *, context: TransportContext | None = None
    ) -> bool:
        workspace = self.rs_workspace
        if (
            self.disabled
            or workspace is None
            or not _stream_compatible(workspace, self.device)
            or (
                (TransportContext.current() if context is None else context)
                is TransportContext.SM_CONTENDED_DBO
            )
            or not inp.is_cuda
            or not inp.is_contiguous()
            or inp.dim() != 2
            or inp.dtype != self.dtype
            or inp.shape[0] <= 0
            or inp.shape[0] % self.world_size != 0
            or inp.data_ptr() % 16 != 0
        ):
            return False
        width = inp.shape[1]
        local_rows = inp.shape[0] // self.world_size
        rs_envelope = getattr(self, "rs_envelope", None)
        if rs_envelope and (dec := rs_envelope.get(width)) is not None:
            if not dec.allows(local_rows):
                return False
        else:
            rs_max_rows = getattr(self, "rs_max_rows", None)
            if rs_max_rows:
                if local_rows > rs_max_rows.get(width, 0):
                    return False
            elif width != self.hidden_dim:
                return False
        return bool(workspace.supports(inp))

    def allows_reduce_scatter_shape(self, local_rows: int, width: int) -> bool:
        """Collective-deterministic shape check for PCIe IPC reduce-scatter."""
        workspace = self.rs_workspace
        if (
            self.disabled
            or workspace is None
            or self.dtype is None
            or not _stream_compatible(workspace, self.device)
            or local_rows <= 0
            or width <= 0
            or (width * self.dtype.itemsize) % 16 != 0
        ):
            return False
        shard_numel = local_rows * width
        max_numel = getattr(workspace, "max_numel", None)
        if isinstance(max_numel, int) and shard_numel > max_numel:
            return False
        if getattr(workspace, "int8_enabled", False) and (
            width % 128 != 0 or shard_numel % 128 != 0
        ):
            return False
        rs_envelope = getattr(self, "rs_envelope", None)
        if rs_envelope and (dec := rs_envelope.get(width)) is not None:
            return dec.allows(local_rows)
        rs_max_rows = getattr(self, "rs_max_rows", None)
        if rs_max_rows:
            return local_rows <= rs_max_rows.get(width, 0)
        return width == self.hidden_dim

    def reduce_scatter(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self.rs_workspace is not None
        if out is None:
            return self.rs_workspace.reduce_scatter(inp)
        if _valid_rs_output_buffer(inp, out, self.world_size):
            return self.rs_workspace.reduce_scatter(inp, out=out)
        result = self.rs_workspace.reduce_scatter(inp)
        return out.copy_(result)

    def _resolve_dispatch_codec(self, inp: torch.Tensor) -> str | None:
        """Select wire codec (`"bf16"` / `"int8"`) for a validated 2D tensor."""
        workspace = self.workspace
        assert workspace is not None
        rows, width = inp.shape
        ar_codec = getattr(self, "ar_codec", "bf16")
        ar_envelope = getattr(self, "ar_envelope", None)
        dec = ar_envelope.get(width) if ar_envelope else None
        if ar_codec == "bf16":
            if dec is not None:
                if not dec.allows(rows):
                    return None
            else:
                ar_max_rows = getattr(self, "ar_max_rows", None)
                if ar_max_rows and rows > ar_max_rows.get(width, 0):
                    return None
            return "bf16" if workspace.supports(inp) else None
        if ar_codec == "int8":
            if dec is not None:
                if not dec.allows(rows):
                    return None
            else:
                ar_max_rows = getattr(self, "ar_max_rows", None)
                if ar_max_rows and rows > ar_max_rows.get(width, 0):
                    return None
            return "int8" if workspace.supports(inp, codec="int8") else None
        # ar_codec == "auto"
        if dec is not None:
            chosen = dec.codec_for(rows)
            if chosen is None:
                return None
            if workspace.supports(inp, codec=chosen):
                return chosen
            if chosen == "int8" and workspace.supports(inp, codec="bf16"):
                return "bf16"
            return None
        ar_max_rows = getattr(self, "ar_max_rows", None)
        if ar_max_rows and rows > ar_max_rows.get(width, 0):
            return None
        preferred = (
            "int8"
            if rows * width * inp.element_size() >= _AUTO_AR_UNCALIBRATED_INT8_MIN_BYTES
            else "bf16"
        )
        fallback = "bf16" if preferred == "int8" else "int8"
        if workspace.supports(inp, codec=preferred):
            return preferred
        if workspace.supports(inp, codec=fallback):
            return fallback
        return None

    def allows_gather_row_bytes(self, row_bytes: int, rows: int) -> bool:
        """Collective-deterministic shape check for PCIe IPC all-gather."""
        if (
            self.disabled
            or self.workspace is None
            or self.dtype is None
            or not _stream_compatible(self.workspace, self.device)
            or rows <= 0
            or row_bytes <= 0
            or row_bytes % self.dtype.itemsize != 0
        ):
            return False
        width = row_bytes // self.dtype.itemsize
        max_numel = getattr(self.workspace, "max_numel", None)
        if isinstance(max_numel, int) and rows * width > max_numel:
            return False
        ag_envelope = getattr(self, "ag_envelope", None)
        if ag_envelope and (dec := ag_envelope.get(width)) is not None:
            return dec.allows(rows)
        return rows <= self.max_rows.get(width, 0)

    def should_use(
        self, inp: torch.Tensor, *, context: TransportContext | None = None
    ) -> bool:
        workspace = self.workspace
        if (
            self.disabled
            or workspace is None
            or not _stream_compatible(workspace, self.device)
            or (
                (TransportContext.current() if context is None else context)
                is TransportContext.SM_CONTENDED_DBO
            )
            or not inp.is_cuda
            or not inp.is_contiguous()
            or inp.dim() != 2
            or inp.dtype != self.dtype
        ):
            return False
        rows, width = inp.shape
        if width not in self.widths or rows <= 0:
            return False
        return self._resolve_dispatch_codec(inp) is not None

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.workspace is not None
        ar_codec = getattr(self, "ar_codec", "bf16")
        if ar_codec == "bf16":
            return self.workspace.all_reduce(inp)
        if ar_codec == "int8":
            return self.workspace.all_reduce(inp, codec="int8")
        chosen = self._resolve_dispatch_codec(inp)
        assert chosen is not None
        return self.workspace.all_reduce(inp, codec=chosen)

    def _workspace_supports_moe_codec(self, shared: torch.Tensor, codec: str) -> bool:
        workspace = self.workspace
        if workspace is None or not hasattr(workspace, "all_reduce_moe"):
            return False
        supports_moe = getattr(workspace, "supports_all_reduce_moe", None)
        if not callable(supports_moe):
            return codec == "bf16"
        if codec == "int8":
            try:
                return bool(supports_moe(shared, codec="int8"))
            except TypeError:
                return False
        try:
            return bool(supports_moe(shared, codec="bf16"))
        except TypeError:
            return bool(supports_moe(shared))

    def resolve_moe_codec(
        self,
        shared: torch.Tensor,
        *,
        max_bf16_tokens: int,
        context: TransportContext | None = None,
    ) -> str | None:
        """Select wire codec (`"int8"` / `"bf16"`) for fused MoE all-reduce.

        INT8 fused MoE (`STAGED_INT8` / `STAGED_RING_INT8`) scales cleanly across
        the full calibrated `ar_max_rows` range without the BF16 all-to-all
        `max_bf16_tokens` cap. Falls back to BF16 fused MoE when `codec="bf16"`
        (or when INT8 MoE is unavailable in the installed FlashInfer build)
        provided `rows <= max_bf16_tokens`.
        """
        if not self.should_use(shared, context=context):
            return None
        chosen = self._resolve_dispatch_codec(shared)
        if chosen == "int8" and self._workspace_supports_moe_codec(shared, "int8"):
            return "int8"
        if shared.shape[0] <= max_bf16_tokens and self._workspace_supports_moe_codec(
            shared, "bf16"
        ):
            return "bf16"
        return None

    def _workspace_all_reduce_moe_accepts_codec(self) -> bool:
        workspace = self.workspace
        if workspace is None:
            return False
        cached = getattr(self, "_moe_codec_kwarg_cache", None)
        if cached is not None and cached[0] is workspace:
            return cached[1]
        accepts = _callable_accepts_codec_kwarg(
            getattr(workspace, "all_reduce_moe", None)
        )
        self._moe_codec_kwarg_cache = (workspace, accepts)
        return accepts

    def all_reduce_moe(
        self,
        routes: torch.Tensor,
        route_weights: torch.Tensor,
        route_ids: torch.Tensor,
        shared: torch.Tensor,
        *,
        codec: str,
    ) -> torch.Tensor:
        assert self.workspace is not None
        if codec == "int8" or self._workspace_all_reduce_moe_accepts_codec():
            return self.workspace.all_reduce_moe(
                routes, route_weights, route_ids, shared, codec=codec
            )
        return self.workspace.all_reduce_moe(routes, route_weights, route_ids, shared)

    def supports_all_reduce_post_collapse(
        self,
        tensor: torch.Tensor,
        *,
        max_bytes: int | None = None,
        context: TransportContext | None = None,
        mxfp8_mode: int = 0,
    ) -> bool:
        """Whether FlashInfer's 2D multi-CTA fused AllReduce + mHC PostCollapse
        + RMSNorm (+ optional FI!28 MXFP8 quantization) supports `tensor`."""
        workspace = self.workspace
        if (
            self.disabled
            or workspace is None
            or self.world_size != 8
            or mxfp8_mode not in (0, 1, 2)
            or not _stream_compatible(workspace, self.device)
            or (
                (TransportContext.current() if context is None else context)
                is TransportContext.SM_CONTENDED_DBO
            )
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.dim() != 2
            or tensor.dtype != torch.bfloat16
            or self.dtype != torch.bfloat16
        ):
            return False
        rows, width = tensor.shape
        if rows <= 0 or width not in self.widths:
            return False
        if mxfp8_mode != 0 and width % 128 != 0:
            return False
        supports_fn = getattr(workspace, "supports_all_reduce_post_collapse", None)
        if not callable(supports_fn) or not hasattr(
            workspace, "all_reduce_post_collapse"
        ):
            return False
        if mxfp8_mode != 0 and not _workspace_supports_post_collapse_mxfp8(
            workspace, "all_reduce_post_collapse"
        ):
            return False
        kwargs: dict[str, Any] = {}
        if max_bytes is not None:
            kwargs["max_bytes"] = max_bytes
        if mxfp8_mode != 0:
            kwargs["mxfp8_mode"] = mxfp8_mode
        return bool(supports_fn(tensor, **kwargs))

    def supports_all_reduce_moe_post_collapse(
        self,
        shared: torch.Tensor,
        route_weights: torch.Tensor | None = None,
        *,
        max_bytes: int | None = None,
        context: TransportContext | None = None,
        mxfp8_mode: int = 0,
    ) -> bool:
        """Whether FlashInfer's 2D multi-CTA fused MoE (TopK=3/6) AllReduce +
        mHC PostCollapse + RMSNorm (+ optional FI!28 MXFP8 quantization)
        supports `shared`."""
        if not self.supports_all_reduce_post_collapse(
            shared, max_bytes=max_bytes, context=context, mxfp8_mode=mxfp8_mode
        ):
            return False
        assert self.workspace is not None
        if not hasattr(self.workspace, "all_reduce_moe_post_collapse"):
            return False
        if mxfp8_mode != 0 and not _workspace_supports_post_collapse_mxfp8(
            self.workspace, "all_reduce_moe_post_collapse"
        ):
            return False
        return route_weights is None or (
            route_weights.dim() == 2
            and route_weights.shape[0] == shared.shape[0]
            and route_weights.shape[1] in (3, 6)
        )

    def all_reduce_post_collapse(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        *,
        write_aux: bool = False,
        inplace_residual: bool = False,
        mxfp8_mode: int = 0,
        mxfp8_pad_rows: int = 0,
        mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
        | None = None,
        enable_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.workspace is not None
        extra_kwargs: dict[str, Any] = {}
        if mxfp8_mode != 0:
            extra_kwargs["mxfp8_mode"] = mxfp8_mode
            extra_kwargs["mxfp8_pad_rows"] = mxfp8_pad_rows
            extra_kwargs["mxfp8_out"] = mxfp8_out
        return self.workspace.all_reduce_post_collapse(
            inp,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            write_aux=write_aux,
            inplace_residual=inplace_residual,
            enable_pdl=enable_pdl,
            **extra_kwargs,
        )

    def all_reduce_moe_post_collapse(
        self,
        routes: torch.Tensor,
        route_weights: torch.Tensor,
        route_ids: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        *,
        write_aux: bool = False,
        inplace_residual: bool = False,
        mxfp8_mode: int = 0,
        mxfp8_pad_rows: int = 0,
        mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
        | None = None,
        enable_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.workspace is not None
        extra_kwargs: dict[str, Any] = {}
        if mxfp8_mode != 0:
            extra_kwargs["mxfp8_mode"] = mxfp8_mode
            extra_kwargs["mxfp8_pad_rows"] = mxfp8_pad_rows
            extra_kwargs["mxfp8_out"] = mxfp8_out
        return self.workspace.all_reduce_moe_post_collapse(
            routes,
            route_weights,
            route_ids,
            shared,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            write_aux=write_aux,
            inplace_residual=inplace_residual,
            enable_pdl=enable_pdl,
            **extra_kwargs,
        )

    def _workspaces(self) -> list[Any]:
        return [
            ws
            for ws in (self.workspace, self.ag_workspace, self.rs_workspace)
            if ws is not None
        ]

    def capture(self):
        """Move the single-stream workspaces to and from the capture stream."""
        return _rebind_around(self.device, self._workspaces())

    def cudagraph_pre_capture_key(self) -> tuple[type, int]:
        return (type(self), id(self))

    def prepare_for_cudagraph_capture(
        self,
        num_tokens: int,
        attn_metadata: Any | None,
    ) -> None:
        """Resolve PCIe IPC all-reduce launch configs outside CUDA graph capture
        for batch sizes not covered by initial setup (e.g. speculator shapes)."""
        if (
            self.disabled
            or self.workspace is None
            or self.dtype is None
            or num_tokens <= 0
        ):
            return
        prepare_fn = getattr(self.workspace, "prepare", None)
        if not callable(prepare_fn):
            return
        missing = [
            (num_tokens, width)
            for width in sorted(self.widths)
            if num_tokens <= self.ar_max_rows.get(width, 0)
            and (num_tokens, width) not in self._prepared_shapes
        ]
        if missing:
            ar_codec = getattr(self, "ar_codec", "bf16")
            if ar_codec == "bf16":
                prepare_fn(missing, dtype=self.dtype)
            else:
                # Both `"auto"` and explicit `"int8"` need BF16 prepared too
                # because `all_reduce_moe` resolves BF16 launch configs.
                prepare_fn(missing, dtype=self.dtype, codec="bf16")
                prepare_fn(missing, dtype=self.dtype, codec="int8")
            self._prepared_shapes.update(missing)

    def destroy(self) -> None:
        self._prepared_shapes.clear()
        self._moe_codec_kwarg_cache = None
        for workspace in self._workspaces():
            workspace.destroy()
        self.workspace = self.ag_workspace = self.rs_workspace = None


class FlashInferPcieIpcAllGather:
    """vLLM lifecycle wrapper for FlashInfer's PCIe IPC all-gather.

    It takes the tensor-parallel all-gathers of the shard widths tuned at
    setup: the vocabulary-parallel logits, the outputs of column-parallel
    linears that gather them and modules' `tp_all_gather_width` shards. The
    widest width's rows up to the largest CUDA Graph batch that fit the
    workspace VRAM cap size the workspace; startup calibration measures the
    exact per-width winning upper envelope against PyNccl.
    """

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
        *,
        env_var: str = "VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC",
    ) -> None:
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.dtype: torch.dtype | None = None
        self.widths: frozenset[int] = frozenset()
        self._prepared_shapes: set[tuple[int, int]] = set()
        self.ag_envelope: dict[int, EnvelopeDecision] = {}
        # Width -> the most rows a shard of that width may have.
        self.max_rows: dict[int, int] = {}
        self.disabled = not _eligible(
            "all-gather",
            env_var,
            _pcie_ipc_ag_rs_available,
            self.rank,
            self.world_size,
            tune_group,
        )

    @property
    def initialized(self) -> bool:
        return not self.disabled and self.workspace is not None

    def setup(
        self,
        *,
        widths: Iterable[int],
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path,
        max_shard_bytes: int | None = None,
        pynccl_comm: Any | None = None,
        envelope_timer: TimerFn | None = None,
        dma_ring: "PcieDmaRing | None" = None,
    ) -> None:
        """Allocate the workspace, tune `_tune_batches`, and calibrate vs PyNccl."""
        if self.disabled or self.workspace is not None:
            return
        if max_shard_bytes is None:
            max_shard_bytes = _all_gather_workspace_max_shard_bytes(
                world_size=self.world_size
            )
        sizes = [int(size) for size in capture_sizes if size > 0]
        if dtype not in _SUPPORTED_DTYPES or not sizes or max_shard_bytes <= 0:
            self.disabled = True
            return
        max_shard_numel = max_shard_bytes // dtype.itemsize
        widths = sorted(
            {
                int(w)
                for w in widths
                if 0 < int(w) <= max_shard_numel and int(w) * dtype.itemsize % 16 == 0
            }
        )
        if not widths:
            self.disabled = True
            return
        cap_rows = {
            width: min(max(sizes), max_shard_numel // width) for width in widths
        }
        max_numel = max(rows * width for width, rows in cap_rows.items())
        # FlashInfer tunes each width only at the batches that fit max_numel.
        batches = _tune_batches(max(cap_rows.values()), sizes)

        self.dtype = dtype
        workspace = flashinfer_comm.PcieIpcAllGatherWorkspace(
            group=self.group,
            max_numel=max_numel,
            dtype=dtype,
            tune_batches=batches,
            tune_cache=str(tune_cache),
        )
        self.workspace = workspace
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        workspace.tune(widths)
        self.widths = frozenset(widths)
        self.ag_envelope = {}
        self.max_rows = dict(cap_rows)
        if _can_calibrate_against_pynccl(pynccl_comm, self.device, envelope_timer):
            cal_rows = tuple(sorted({*batches, *sizes}))
            ag_candidates = {
                w: [r for r in cal_rows if r <= cap] or [cap]
                for w, cap in cap_rows.items()
            }
            self.ag_envelope = _calibrate_collective_envelope(
                op_kind="all_gather",
                widths_to_candidates=ag_candidates,
                dtype=dtype,
                world_size=self.world_size,
                rank=self.rank,
                device=self.device,
                tune_group=self.tune_group,
                tune_cache=tune_cache,
                workspace=workspace,
                pynccl_comm=pynccl_comm,
                envelope_timer=envelope_timer,
                dma_ring=dma_ring,
            )
            self.max_rows = {
                w: dec.max_winning_rows for w, dec in self.ag_envelope.items()
            }
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-gather for TP%d, widths=%s, "
            "dtype=%s, max rows per width=%s.",
            self.world_size,
            tuple(widths),
            dtype,
            tuple(self.max_rows.get(w, 0) for w in widths),
        )

    def _workspace_width(self, inp: torch.Tensor) -> int | None:
        """The width of `inp`'s rows in workspace elements. The gather only
        moves bytes, so any dtype whose rows are whole workspace elements
        (e.g. int32 indices) reuses the tuned widths."""
        if self.dtype is None or inp.dtype.is_complex:
            return None
        if inp.dtype == self.dtype:
            return inp.shape[1]
        row_bytes = inp.shape[1] * inp.dtype.itemsize
        if row_bytes % self.dtype.itemsize:
            return None
        return row_bytes // self.dtype.itemsize

    def allows_gather_row_bytes(self, row_bytes: int, rows: int) -> bool:
        """Collective-deterministic shape check for PCIe IPC all-gather."""
        if (
            self.disabled
            or self.workspace is None
            or self.dtype is None
            or not _stream_compatible(self.workspace, self.device)
            or rows <= 0
            or row_bytes <= 0
            or row_bytes % self.dtype.itemsize != 0
        ):
            return False
        width = row_bytes // self.dtype.itemsize
        max_numel = getattr(self.workspace, "max_numel", None)
        if isinstance(max_numel, int) and rows * width > max_numel:
            return False
        ag_envelope = getattr(self, "ag_envelope", None)
        if ag_envelope and (dec := ag_envelope.get(width)) is not None:
            return dec.allows(rows)
        return rows <= self.max_rows.get(width, 0)

    def should_use(
        self,
        inp: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        context: TransportContext | None = None,
    ) -> bool:
        """Whether `inp`, a `[rows, width]` shard, falls in the winning envelope."""
        if (
            self.disabled
            or self.workspace is None
            or not _stream_compatible(self.workspace, self.device)
            or inp.dim() != 2
            or (
                (TransportContext.current() if context is None else context)
                is TransportContext.SM_CONTENDED_DBO
            )
        ):
            return False
        width = self._workspace_width(inp)
        if (
            width is None
            or not inp.is_cuda
            or not inp.is_contiguous()
            or inp.shape[0] <= 0
            or inp.data_ptr() % 16 != 0
            or (out is not None and not _valid_output_buffer(inp, out, self.world_size))
        ):
            return False
        ag_envelope = getattr(self, "ag_envelope", None)
        if ag_envelope and (dec := ag_envelope.get(width)) is not None:
            return dec.allows(inp.shape[0])
        return inp.shape[0] <= self.max_rows.get(width, 0)

    def all_gather(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The `[world_size * rows, width]` rank-major gather of `inp`."""
        assert self.workspace is not None and self.dtype is not None
        shard = inp.view(self.dtype)
        config = self.workspace.tuned_launch_config(shard)
        if out is None:
            return self.workspace.all_gather(shard, config=config).view(inp.dtype)
        self.workspace.all_gather(shard, out=out.view(self.dtype), config=config)
        return out

    def capture(self):
        return _rebind_around(
            self.device, [] if self.workspace is None else [self.workspace]
        )

    def cudagraph_pre_capture_key(self) -> tuple[type, int]:
        return (type(self), id(self))

    def prepare_for_cudagraph_capture(
        self,
        num_tokens: int,
        attn_metadata: Any | None,
    ) -> None:
        """Resolve PCIe IPC all-gather launch configs outside CUDA graph capture
        for batch sizes not covered by initial setup."""
        if (
            self.disabled
            or self.workspace is None
            or self.dtype is None
            or num_tokens <= 0
        ):
            return
        prepare_fn = getattr(self.workspace, "prepare", None)
        if not callable(prepare_fn):
            return
        candidate_rows = {num_tokens}
        if self.world_size > 1:
            candidate_rows.add(cdiv(num_tokens, self.world_size))
        missing = [
            (rows, width)
            for rows in sorted(candidate_rows)
            for width in sorted(self.widths)
            if rows <= self.max_rows.get(width, 0)
            and (rows, width) not in self._prepared_shapes
        ]
        if missing:
            prepare_fn(missing, dtype=self.dtype)
            self._prepared_shapes.update(missing)

    def destroy(self) -> None:
        self._prepared_shapes.clear()
        if self.workspace is not None:
            self.workspace.destroy()
            self.workspace = None


def _tune_batches(max_rows: int, graph_batches: Sequence[int]) -> tuple[int, ...]:
    """Log-spaced row counts up to `max_rows`, preserving graph endpoints."""
    if max_rows <= 0:
        return ()
    limit = int(max_rows)
    batches: set[int] = {1, limit, *_log_spaced_anchors(limit)}
    eligible = [int(rows) for rows in graph_batches if 0 < int(rows) <= limit]
    if eligible:
        batches.add(min(eligible))
        batches.add(max(eligible))
    return tuple(sorted(batches))


def all_gather_widths(
    models: Iterable[torch.nn.Module],
    dtype: torch.dtype | None = None,
    *,
    include_dcp: bool = False,
    include_dcp_prefill: bool = True,
    include_tpc: bool = False,
) -> set[int]:
    """Shard widths of the tensor-parallel (and optionally shared-DCP /
    shared-TPC) all-gathers of the models' forward: vocabulary-parallel LM
    heads, gathering column-parallel linears, modules declaring
    `tp_all_gather_width` / `tp_all_gather_widths`, (when `include_dcp`)
    `dcp_all_gather_widths` plus `MLADCPManager` query/LSE gathers, and (when
    `include_tpc`) `tpc_all_gather_widths`.

    A module whose shards have another element type than `dtype` names it in
    `tp_all_gather_dtype` or as `(width, elem_dtype)` pairs; its width is
    converted to `dtype` elements."""
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    widths: set[int] = set()
    for module in (m for model in models for m in model.modules()):
        if isinstance(module, ParallelLMHead) and module.tp_size > 1:
            widths.add(module.num_embeddings_per_partition)
        elif (
            isinstance(module, ColumnParallelLinear)
            and module.gather_output
            and module.tp_size > 1
        ):
            widths.add(module.output_size_per_partition)
        single = getattr(module, "tp_all_gather_width", None)
        if single:
            converted = _convert_width_to_dtype(
                single, getattr(module, "tp_all_gather_dtype", None), dtype
            )
            if converted is not None:
                widths.add(converted)
        tp_specs = getattr(module, "tp_all_gather_widths", None)
        if tp_specs:
            widths.update(_collect_width_specs(tp_specs, dtype))
        if include_dcp:
            dcp_specs = getattr(module, "dcp_all_gather_widths", None)
            if dcp_specs:
                widths.update(_collect_width_specs(dcp_specs, dtype))
            if include_dcp_prefill:
                prefill_specs = getattr(module, "dcp_prefill_all_gather_widths", None)
                if prefill_specs:
                    widths.update(_collect_width_specs(prefill_specs, dtype))
            dcp_manager = getattr(module, "dcp_manager", None)
            mgr_specs = (
                getattr(dcp_manager, "dcp_all_gather_widths", None)
                if dcp_manager is not None
                else None
            )
            if mgr_specs:
                widths.update(_collect_width_specs(mgr_specs, dtype))
        if include_tpc:
            tpc_specs = getattr(module, "tpc_all_gather_widths", None)
            if tpc_specs:
                widths.update(_collect_width_specs(tpc_specs, dtype))
    return widths


def dcp_reduce_scatter_widths(
    models: Iterable[torch.nn.Module], dtype: torch.dtype | None = None
) -> set[int]:
    """Shard widths of shared-DCP reduce-scatters (e.g. MLA `ag_rs` heads).

    Reduce-scatter performs floating-point SUM reduction, so only widths whose
    element dtype matches `dtype` are included."""
    widths: set[int] = set()
    for module in (m for model in models for m in model.modules()):
        rs_specs = getattr(module, "dcp_reduce_scatter_widths", None)
        if rs_specs:
            widths.update(_collect_width_specs(rs_specs, dtype, exact_dtype=True))
        dcp_manager = getattr(module, "dcp_manager", None)
        mgr_specs = (
            getattr(dcp_manager, "dcp_reduce_scatter_widths", None)
            if dcp_manager is not None
            else None
        )
        if mgr_specs:
            widths.update(_collect_width_specs(mgr_specs, dtype, exact_dtype=True))
    return widths


def all_reduce_widths(models: Iterable[torch.nn.Module]) -> set[int]:
    """Output widths of the models' row-parallel linears that all-reduce
    their own output."""
    from vllm.model_executor.layers.linear import RowParallelLinear

    return {
        module.output_size_per_partition
        for model in models
        for module in model.modules()
        if isinstance(module, RowParallelLinear)
        and module.reduce_results
        and module.tp_size > 1
    }


def _group_shares_tp_pcie_ipc(tp_group: Any, peer_group: Any | None) -> bool:
    """Whether `peer_group` shares TP's FlashInfer PCIe IPC workspaces."""
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    if peer_group is None or peer_group.world_size <= 1:
        return False
    tp_comm = tp_group.device_communicator
    peer_comm = peer_group.device_communicator
    if not isinstance(tp_comm, CudaCommunicator) or not isinstance(
        peer_comm, CudaCommunicator
    ):
        return False
    return (
        tp_comm.fi_pcie_ipc_ag_comm is not None
        and peer_comm.fi_pcie_ipc_ag_comm is tp_comm.fi_pcie_ipc_ag_comm
    ) or (
        tp_comm.fi_pcie_ipc_ar_comm is not None
        and peer_comm.fi_pcie_ipc_ar_comm is tp_comm.fi_pcie_ipc_ar_comm
    )


def _dcp_shares_tp_pcie_ipc(tp_group: Any) -> bool:
    """Whether the DCP group shares TP's FlashInfer PCIe IPC workspaces."""
    from vllm.distributed import parallel_state

    return _group_shares_tp_pcie_ipc(tp_group, parallel_state._DCP)


def _tpc_shares_tp_pcie_ipc(tp_group: Any) -> bool:
    """Whether the token-parallel (`tpc`) group shares TP's PCIe IPC workspaces."""
    from vllm.distributed import parallel_state

    return _group_shares_tp_pcie_ipc(tp_group, parallel_state._TPC)


def dp_all_gather_widths(
    models: Iterable[torch.nn.Module],
    dtype: torch.dtype,
    hidden_size: int,
) -> set[int]:
    """Packed row widths (in `dtype` elements) for TP=1 DP MoE `all_gatherv`.

    `UniformAllGather` packs `[a1q, topk_weights, topk_ids, (a1q_scale)]` into
    one 16-byte-aligned byte buffer per layer (or `[topk_weights, topk_ids,
    (a1q_scale)]` when `a1q` alone takes `PcieDmaRing`). Intentionally omits
    unpacked `a1q` widths so multi-tensor MoE dispatches stay fused into one
    PCIe IPC collective instead of splitting per tensor.
    """
    itemsize = dtype.itemsize
    if hidden_size <= 0 or itemsize <= 0 or (hidden_size * itemsize) % 16 != 0:
        return set()
    top_ks: set[int] = set()
    for model in models:
        cfg = getattr(model, "config", None)
        for attr in ("num_experts_per_tok", "dspark_num_experts_per_tok"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                top_ks.add(val)
        for module in model.modules():
            tk = getattr(module, "top_k", None)
            if isinstance(tk, int) and tk > 0:
                top_ks.add(tk)
            router = getattr(module, "router", None)
            rtk = getattr(router, "top_k", None) if router is not None else None
            if isinstance(rtk, int) and rtk > 0:
                top_ks.add(rtk)
    if not top_ks:
        top_ks.add(8)

    align = 16
    a1_bf16_bytes = ((hidden_size * itemsize + align - 1) // align) * align
    a1_fp8_bytes = ((hidden_size + align - 1) // align) * align
    mxfp8_scale_bytes = (
        ((hidden_size // 32 + align - 1) // align) * align
        if hidden_size % 128 == 0
        else 0
    )
    a1_fp4_bytes = (
        ((hidden_size * 5 // 8 + align - 1) // align) * align
        if hidden_size % 128 == 0
        and envs.VLLM_AG_PCIE_DMA_CODEC.strip().lower() == "fp4_ring"
        else 0
    )

    widths: set[int] = set()
    for k in sorted(top_ks):
        tk_bytes = ((4 * k + align - 1) // align) * align
        # BF16 dispatch: [a1_bf16, topk_weights, topk_ids] and routing-only aux.
        for total_bytes in (a1_bf16_bytes + 2 * tk_bytes, 2 * tk_bytes):
            if total_bytes % 16 == 0 and total_bytes % itemsize == 0:
                widths.add(total_bytes // itemsize)
        # MXFP8 dispatch: [a1q_fp8, topk_weights, topk_ids, a1q_scale] and aux.
        if mxfp8_scale_bytes > 0:
            for total_bytes in (
                a1_fp8_bytes + 2 * tk_bytes + mxfp8_scale_bytes,
                2 * tk_bytes + mxfp8_scale_bytes,
            ):
                if total_bytes % 16 == 0 and total_bytes % itemsize == 0:
                    widths.add(total_bytes // itemsize)
        # Opt-in NVFP4 packed dispatch: [a1q_fp4, topk_weights, topk_ids].
        if a1_fp4_bytes > 0:
            total_bytes = a1_fp4_bytes + 2 * tk_bytes
            if total_bytes % 16 == 0 and total_bytes % itemsize == 0:
                widths.add(total_bytes // itemsize)
    return widths


def _warmup_dp_flashinfer_pcie_ipc(
    worker: "Worker",
    *,
    capture_sizes: Sequence[int],
    tune_dir: Path,
    dtype: torch.dtype,
    models: Sequence[torch.nn.Module],
    envelope_timer: TimerFn | None = None,
) -> None:
    """Initialize owned PCIe IPC AG + RS workspaces on a single-node TP=1 DP group."""
    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    dp_group = parallel_state._DP
    if dp_group is None or dp_group.world_size <= 1:
        return
    communicator = dp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator) or not getattr(
        communicator, "_owns_fi_pcie_ipc_comms", False
    ):
        return
    ar_comm = communicator.fi_pcie_ipc_ar_comm
    ag_comm = communicator.fi_pcie_ipc_ag_comm
    if not any(c is not None and not c.disabled for c in (ar_comm, ag_comm)):
        return

    ranks = "-".join(str(rank) for rank in dp_group.ranks)
    hidden_dim = worker.model_config.get_hidden_size()
    pynccl_comm = communicator.pynccl_comm
    dma_ring = communicator.pcie_dma_ring
    if dma_ring is not None and dma_ring.disabled:
        dma_ring = None
    sharded_min = getattr(dma_ring, "sharded_min_bytes", 0)
    sharded_dma = (
        dma_ring
        if (
            dma_ring is not None
            and isinstance(sharded_min, int)
            and not isinstance(sharded_min, bool)
            and sharded_min > 0
        )
        else None
    )
    if ar_comm is not None and not ar_comm.disabled:
        ar_comm.setup_reduce_scatter_only(
            hidden_dim=hidden_dim,
            dtype=dtype,
            capture_sizes=capture_sizes,
            tune_cache=tune_dir / f"pcie_ipc_allreduce_dp_{ranks}.json",
            rs_widths=(hidden_dim,),
            pynccl_comm=pynccl_comm,
            envelope_timer=envelope_timer,
            dma_ring=sharded_dma,
        )
    if ag_comm is not None and not ag_comm.disabled:
        dp_widths = dp_all_gather_widths(models, dtype, hidden_dim)
        ag_comm.setup(
            widths=dp_widths,
            dtype=dtype,
            capture_sizes=capture_sizes,
            tune_cache=tune_dir / f"pcie_ipc_dp_allgather_{ranks}.json",
            max_shard_bytes=_WORKSPACE_MAX_SHARD_BYTES,
            pynccl_comm=pynccl_comm,
            envelope_timer=envelope_timer,
            dma_ring=sharded_dma,
        )


def warmup_flashinfer_pcie_ipc(worker: "Worker") -> None:
    """Initialize TP (and shared-DCP / TP=1 DP) PCIe IPC collectives before capture."""
    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        flashinfer_autotune_root,
    )

    tp_group = get_tp_group()
    from vllm.distributed.device_communicators.pcie_ipc_vocab_all_to_all import (
        warmup_pcie_ipc_vocab_all_to_all,
    )
    from vllm.models.kimi_k3.nvidia.ops.sm120_pcie_ipc_ar_attn_res import (
        warmup_sm120_pcie_ipc_attn_res,
    )

    warmup_pcie_ipc_vocab_all_to_all(tp_group)
    warmup_sm120_pcie_ipc_attn_res(tp_group)
    communicator = tp_group.device_communicator
    tp_ar_comm = (
        communicator.fi_pcie_ipc_ar_comm
        if isinstance(communicator, CudaCommunicator)
        else None
    )
    tp_ag_comm = (
        communicator.fi_pcie_ipc_ag_comm
        if isinstance(communicator, CudaCommunicator)
        else None
    )
    tp_comms = [c for c in (tp_ar_comm, tp_ag_comm) if c is not None and not c.disabled]

    dp_group = parallel_state._DP
    dp_comm = (
        dp_group.device_communicator
        if dp_group is not None and dp_group.world_size > 1
        else None
    )
    has_dp_comms = (
        isinstance(dp_comm, CudaCommunicator)
        and getattr(dp_comm, "_owns_fi_pcie_ipc_comms", False)
        and any(
            c is not None and not c.disabled
            for c in (dp_comm.fi_pcie_ipc_ar_comm, dp_comm.fi_pcie_ipc_ag_comm)
        )
    )
    if not tp_comms and not has_dp_comms:
        return

    runner = worker.model_runner
    compilation_config = worker.vllm_config.compilation_config
    base_capture_sizes = compilation_config.cudagraph_capture_sizes
    # Speculative drafters (e.g. DSpark) run at decode request sizes such as
    # M=1..4 that can lie below the target's `cudagraph_capture_sizes` floor
    # (e.g. multiples of `1 + num_spec_tokens = 5`). Include them so PCIe IPC
    # tunes, prepares, and envelope-calibrates small draft shapes instead of
    # falling back to untuned seed configs.
    decode_req_sizes = (
        getattr(compilation_config, "decode_cudagraph_capture_request_sizes", None)
        or ()
    )
    model_state = getattr(runner, "model_state", None)
    inner_capture_sizes = (
        model_state.inner_cudagraph_capture_sizes()
        if model_state is not None
        and hasattr(model_state, "inner_cudagraph_capture_sizes")
        else ()
    )
    extra_capture_sizes = (
        *(
            s
            for s in decode_req_sizes
            if isinstance(s, int) and not isinstance(s, bool) and s > 0
        ),
        *inner_capture_sizes,
    )
    capture_sizes = (
        sorted({*(base_capture_sizes or ()), *extra_capture_sizes})
        if extra_capture_sizes
        else base_capture_sizes
    )
    eager_synthesized = False
    if not capture_sizes:
        eager_max_rows = int(envs.VLLM_PCIE_IPC_EAGER_MAX_ROWS)
        if eager_max_rows <= 0:
            return
        max_batched = int(
            getattr(
                getattr(worker.vllm_config, "scheduler_config", None),
                "max_num_batched_tokens",
                0,
            )
            or 0
        )
        eager_cap = (
            min(eager_max_rows, max_batched) if max_batched > 0 else eager_max_rows
        )
        capture_sizes = list(_tune_batches(eager_cap, ()))
        if not capture_sizes:
            return
        eager_synthesized = True
        logger.info_once(
            "Synthesizing eager PCIe IPC calibration sizes up to %d rows "
            "(VLLM_PCIE_IPC_EAGER_MAX_ROWS=%d).",
            eager_cap,
            eager_max_rows,
        )

    # The tuned launches depend on the GPUs, the group and the workspace, which
    # FlashInfer keys each entry by, not on the model configuration: one
    # directory per cache root, so a new release or configuration reuses them.
    tune_dir = flashinfer_autotune_root() / "pcie_ipc"
    tune_dir.mkdir(parents=True, exist_ok=True)
    dtype = worker.model_config.dtype
    # The draft model of speculative decoding runs collectives too.
    draft = getattr(getattr(runner, "speculator", None), "model", None)
    models = [runner.model]
    if isinstance(draft, torch.nn.Module):
        models.append(draft)

    eager_timer = time_cuda_op if eager_synthesized else None
    if tp_comms:
        assert isinstance(communicator, CudaCommunicator)
        ranks = "-".join(str(rank) for rank in tp_group.ranks)
        dcp_shares_tp = _dcp_shares_tp_pcie_ipc(tp_group)
        tpc_shares_tp = _tpc_shares_tp_pcie_ipc(tp_group)
        pynccl_comm = communicator.pynccl_comm
        # Collectives time against the DMA ring where the ring takes over.
        dma_ring = communicator.pcie_dma_ring
        if dma_ring is not None and dma_ring.disabled:
            dma_ring = None
        owns_dma_ring = getattr(communicator, "_owns_pcie_dma_ring", True)
        ar_min = getattr(dma_ring, "all_reduce_min_bytes", 0)
        sharded_min = getattr(dma_ring, "sharded_min_bytes", 0)
        has_ar_dma = (
            dma_ring is not None
            and owns_dma_ring
            and isinstance(ar_min, int)
            and not isinstance(ar_min, bool)
            and ar_min > 0
        )
        has_sharded_dma = (
            dma_ring is not None
            and isinstance(sharded_min, int)
            and not isinstance(sharded_min, bool)
            and sharded_min > 0
        )
        ar_dma_ring = dma_ring if (has_ar_dma or has_sharded_dma) else None
        ag_dma_ring = dma_ring if has_sharded_dma else None
        if tp_ar_comm is not None:
            rs_widths = (
                dcp_reduce_scatter_widths(models, dtype) if dcp_shares_tp else set()
            )
            tp_ar_comm.setup(
                hidden_dim=worker.model_config.get_hidden_size(),
                dtype=dtype,
                capture_sizes=capture_sizes,
                tune_cache=tune_dir / f"pcie_ipc_allreduce_tp_{ranks}.json",
                widths=all_reduce_widths(models),
                rs_widths=rs_widths,
                pynccl_comm=pynccl_comm,
                envelope_timer=eager_timer,
                dma_ring=ar_dma_ring,
            )
        if tp_ag_comm is not None:
            from vllm.config import CUDAGraphMode

            cudagraph_mode = getattr(
                worker.vllm_config.compilation_config, "cudagraph_mode", None
            )
            include_dcp_prefill = cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            tp_ag_comm.setup(
                widths=all_gather_widths(
                    models,
                    dtype,
                    include_dcp=dcp_shares_tp,
                    include_dcp_prefill=include_dcp_prefill,
                    include_tpc=tpc_shares_tp,
                ),
                dtype=dtype,
                capture_sizes=capture_sizes,
                tune_cache=tune_dir / f"pcie_ipc_tp_allgather_{ranks}.json",
                max_shard_bytes=_all_gather_workspace_max_shard_bytes(
                    include_dcp=dcp_shares_tp,
                    world_size=tp_ag_comm.world_size,
                ),
                pynccl_comm=pynccl_comm,
                envelope_timer=eager_timer,
                dma_ring=ag_dma_ring,
            )

    if has_dp_comms:
        _warmup_dp_flashinfer_pcie_ipc(
            worker,
            capture_sizes=capture_sizes,
            tune_dir=tune_dir,
            dtype=dtype,
            models=models,
            envelope_timer=eager_timer,
        )
