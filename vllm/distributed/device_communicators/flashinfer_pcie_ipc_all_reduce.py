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

from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Largest rank-local shard the PCIe IPC all-gather is tuned for and takes.
# Larger gathers are bandwidth-bound, and tuning time grows with it.
# On dual-socket PCIe TP8 (6000D GLM-5.3 decode), FI IPC beats NCCL RING up to
# 512 KiB/rank (17-30 us vs 21-37 us) and loses above 512 KiB/rank (136 vs
# 117 us at 655 KiB, 139 vs 131 us at 737 KiB, 257 vs 221 us at 1.25 MiB).
_ALL_GATHER_MAX_SHARD_BYTES = 2 << 20
_ALL_GATHER_MAX_SHARD_BYTES_BY_WORLD_SIZE = {8: 512 << 10}
# Single-socket (TP2/TP4) shared-DCP all-gather budget covering decode buckets
# up to 256 tokens (4 MiB/shard). TP8 stays capped at 512 KiB cross-NUMA.
_DCP_ALL_GATHER_MAX_SHARD_BYTES = 4 << 20
# Largest rank-local output shard for multi-width PCIe IPC reduce-scatter,
# matching the 512 KiB cross-NUMA crossover on TP8.
_REDUCE_SCATTER_MAX_SHARD_BYTES = 2 << 20
_REDUCE_SCATTER_MAX_SHARD_BYTES_BY_WORLD_SIZE = {8: 512 << 10}
# Largest all-reduce input, by TP size, the all-reduce takes; larger ones go to
# the next backend (NCCL). RTX PRO 6000 TP8, BF16 [rows, 5120] in graph replay:
# 90 vs 95 us at 144 rows, 129 vs 116 us at 192 and 323 vs 179 us at 384.
_ALL_REDUCE_MAX_BYTES = {8: 3 << 19}


def _all_gather_max_shard_bytes(world_size: int, *, include_dcp: bool = False) -> int:
    """Per-rank shard byte cap for PCIe IPC all-gather at `world_size`."""
    capped = _ALL_GATHER_MAX_SHARD_BYTES_BY_WORLD_SIZE.get(world_size)
    if capped is not None:
        return capped
    return (
        _DCP_ALL_GATHER_MAX_SHARD_BYTES if include_dcp else _ALL_GATHER_MAX_SHARD_BYTES
    )


def _reduce_scatter_max_shard_bytes(world_size: int) -> int:
    """Per-rank output shard byte cap for PCIe IPC reduce-scatter."""
    return _REDUCE_SCATTER_MAX_SHARD_BYTES_BY_WORLD_SIZE.get(
        world_size, _REDUCE_SCATTER_MAX_SHARD_BYTES
    )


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


def _eligible(
    collective: str, available: bool, world_size: int, tune_group: ProcessGroup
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
    ) -> None:
        self.disabled = True
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.ag_rs_requested = all_gather_reduce_scatter
        self.ag_workspace: Any | None = None
        self.rs_workspace: Any | None = None
        self.hidden_dim = 0
        self.widths: frozenset[int] = frozenset()
        self.rs_widths: frozenset[int] = frozenset()
        self.rs_max_rows: dict[int, int] = {}
        self.dtype: torch.dtype | None = None
        self.max_bytes = _ALL_REDUCE_MAX_BYTES.get(self.world_size)
        # Setup is deferred until kernel_warmup, where the model hidden size and
        # exact CUDA Graph buckets are known. Until then dispatch falls through.
        self.disabled = not _eligible(
            "all-reduce", _pcie_ipc_available, self.world_size, tune_group
        )

    @property
    def initialized(self) -> bool:
        return not self.disabled and self.workspace is not None

    def setup(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path,
        widths: Iterable[int] = (),
        rs_widths: Iterable[int] = (),
    ) -> None:
        """Allocate, tune, and prepare the exact graph-capture shapes: every
        capture size of `hidden_dim` and of the other `widths`, up to the rows
        of the workspace sized for `hidden_dim`."""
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
        max_numel = batches[-1] * self.hidden_dim
        shapes = [
            (batch, width)
            for width in sorted({self.hidden_dim, *(int(w) for w in widths)})
            for batch in batches
            if batch * width <= max_numel
        ]
        self.widths = frozenset(width for _, width in shapes)
        workspace = flashinfer_comm.PcieIpcAllReduceWorkspace(
            group=self.group,
            max_numel=max_numel,
            dtype=dtype,
            tune_batches=batches,
            tune_cache=str(tune_cache),
        )
        self.workspace = workspace

        # tune() reuses a complete persisted cache and profiles only cache
        # misses. It is deliberately mandatory: FlashInfer's seed policy was
        # substantially slower than NCCL for the target TP4 decode workload.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        workspace.tune(
            sorted(self.widths),
            dtype=dtype,
            tune_group=self.tune_group,
        )
        workspace.prepare(shapes, dtype=dtype)
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        extra_rs_widths = tuple(int(w) for w in rs_widths)
        if self.ag_rs_requested or extra_rs_widths:
            self._setup_all_gather_reduce_scatter(
                batches, tune_cache, rs_widths=extra_rs_widths
            )
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-reduce for TP%d, widths=%s, "
            "dtype=%s, max_tokens=%d.",
            self.world_size,
            tuple(sorted(self.widths)),
            dtype,
            batches[-1],
        )

    def _setup_all_gather_reduce_scatter(
        self,
        batches: Sequence[int],
        tune_cache: Path,
        *,
        rs_widths: Sequence[int] = (),
    ) -> None:
        """Workspaces for sequence-parallel and shared-DCP AG/RS hand-offs.

        A sequence-parallel step of `batch` tokens moves
        `cdiv(batch, world_size)` rows per rank. Extra `rs_widths` (such as
        shared-DCP MLA head outputs) tune up to `_REDUCE_SCATTER_MAX_SHARD_BYTES`
        per rank-local output shard.
        """
        if not _pcie_ipc_ag_rs_available:
            logger.warning_once(
                "FlashInfer PCIe IPC all-gather/reduce-scatter was requested but "
                "this FlashInfer build does not provide them; using NCCL."
            )
            return
        assert self.dtype is not None
        sp_rows = tuple(sorted({cdiv(batch, self.world_size) for batch in batches}))
        ag_max_shard_numel = (
            _all_gather_max_shard_bytes(self.world_size) // self.dtype.itemsize
        )
        sp_ag_max = 0
        if self.ag_rs_requested:
            sp_ag_max = min(sp_rows[-1], ag_max_shard_numel // self.hidden_dim)
            if sp_ag_max >= 1:
                sp_ag_rows = tuple(r for r in sp_rows if r <= sp_ag_max) or (sp_ag_max,)
                ag_cache = str(
                    tune_cache.with_name(
                        tune_cache.name.replace("allreduce", "allgather")
                    )
                )
                ag_ws = flashinfer_comm.PcieIpcAllGatherWorkspace(
                    group=self.group,
                    max_numel=sp_ag_max * self.hidden_dim,
                    dtype=self.dtype,
                    tune_batches=sp_ag_rows,
                    tune_cache=ag_cache,
                )
                self.ag_workspace = ag_ws
                torch.accelerator.synchronize(self.device)
                ag_ws.rebind_stream()
                ag_ws.tune([self.hidden_dim], cache=ag_cache)
                torch.accelerator.synchronize(self.device)
                ag_ws.rebind_stream()

        extra_rs = sorted(
            {
                int(w)
                for w in rs_widths
                if int(w) > 0 and int(w) * self.dtype.itemsize % 16 == 0
            }
        )
        max_shard_numel = (
            _reduce_scatter_max_shard_bytes(self.world_size) // self.dtype.itemsize
        )
        rs_max_rows: dict[int, int] = {}
        if self.ag_rs_requested:
            sp_rs_max = min(sp_rows[-1], max_shard_numel // self.hidden_dim)
            if sp_rs_max >= 1:
                rs_max_rows[self.hidden_dim] = sp_rs_max
        for width in extra_rs:
            rows_for_width = min(batches[-1], max_shard_numel // width)
            if rows_for_width >= 1:
                rs_max_rows[width] = max(rs_max_rows.get(width, 0), rows_for_width)
        if rs_max_rows:
            rs_widths_sorted = sorted(rs_max_rows)
            rs_max_numel = max(rows * w for w, rows in rs_max_rows.items())
            if extra_rs:
                rs_graph_batches = sorted(
                    {*batches, *(sp_rows if self.ag_rs_requested else ())}
                )
                rs_tune_batches = _tune_batches(
                    max(rs_max_rows.values()), rs_graph_batches
                )
            else:
                sp_rs_limit = rs_max_rows[self.hidden_dim]
                rs_tune_batches = tuple(r for r in sp_rows if r <= sp_rs_limit) or (
                    sp_rs_limit,
                )
            rs_cache = str(
                tune_cache.with_name(
                    tune_cache.name.replace("allreduce", "reducescatter")
                )
            )
            rs_ws = flashinfer_comm.PcieIpcReduceScatterWorkspace(
                group=self.group,
                max_numel=rs_max_numel,
                dtype=self.dtype,
                tune_batches=rs_tune_batches,
                tune_cache=rs_cache,
            )
            if self.world_size == 8 and not getattr(rs_ws, "ordered_4plus4", True):
                logger.warning_once(
                    "FlashInfer PCIe IPC reduce-scatter requires ordered 4+4 "
                    "topology at world_size=8; using NCCL for reduce-scatter."
                )
                rs_ws.destroy()
            else:
                self.rs_workspace = rs_ws
                torch.accelerator.synchronize(self.device)
                rs_ws.rebind_stream()
                rs_ws.tune(rs_widths_sorted, cache=rs_cache)
                torch.accelerator.synchronize(self.device)
                rs_ws.rebind_stream()
                self.rs_widths = frozenset(rs_widths_sorted)
                self.rs_max_rows = rs_max_rows

        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-gather/reduce-scatter for TP%d, "
            "sp_ag_max_rows=%d, rs_widths=%s, rs_max_rows=%s.",
            self.world_size,
            sp_ag_max if self.ag_workspace is not None else 0,
            tuple(sorted(self.rs_widths)),
            tuple(self.rs_max_rows[w] for w in sorted(self.rs_widths)),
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
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> bool:
        workspace = self.ag_workspace
        return bool(
            workspace is not None
            and self._accepts(inp)
            and inp.data_ptr() % 16 == 0
            and (out is None or _valid_output_buffer(inp, out, self.world_size))
            and workspace.supports(inp)
        )

    def all_gather(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self.ag_workspace is not None
        if out is None:
            return self.ag_workspace.all_gather(inp)
        return self.ag_workspace.all_gather(inp, out=out)

    def should_use_reduce_scatter(self, inp: torch.Tensor) -> bool:
        workspace = self.rs_workspace
        if (
            self.disabled
            or workspace is None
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
        rs_max_rows = getattr(self, "rs_max_rows", None)
        if rs_max_rows:
            if local_rows > rs_max_rows.get(width, 0):
                return False
        elif width != self.hidden_dim:
            return False
        return bool(workspace.supports(inp))

    def reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.rs_workspace is not None
        return self.rs_workspace.reduce_scatter(inp)

    def should_use(self, inp: torch.Tensor) -> bool:
        workspace = self.workspace
        return bool(
            not self.disabled
            and workspace is not None
            and inp.is_cuda
            and inp.is_contiguous()
            and inp.dim() == 2
            and inp.shape[1] in self.widths
            and inp.dtype == self.dtype
            and (
                self.max_bytes is None
                or inp.numel() * inp.element_size() <= self.max_bytes
            )
            and workspace.supports(inp)
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.workspace is not None
        return self.workspace.all_reduce(inp)

    def _workspaces(self) -> list[Any]:
        return [
            ws
            for ws in (self.workspace, self.ag_workspace, self.rs_workspace)
            if ws is not None
        ]

    def capture(self):
        """Move the single-stream workspaces to and from the capture stream."""
        return _rebind_around(self.device, self._workspaces())

    def destroy(self) -> None:
        for workspace in self._workspaces():
            workspace.destroy()
        self.workspace = self.ag_workspace = self.rs_workspace = None


class FlashInferPcieIpcAllGather:
    """vLLM lifecycle wrapper for FlashInfer's PCIe IPC all-gather.

    It takes the tensor-parallel all-gathers of the shard widths tuned at
    setup: the vocabulary-parallel logits, the outputs of column-parallel
    linears that gather them and modules' `tp_all_gather_width` shards. The
    widest width's rows up to the largest CUDA Graph batch that fit
    `_ALL_GATHER_MAX_SHARD_BYTES` size the workspace; each width takes as many
    rows as fit it, up to the largest graph batch. Setup tunes the graph
    batches and a ladder of row counts (`_tune_batches`); a count in between
    launches with the next larger tuned batch's configuration.
    """

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
    ) -> None:
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.dtype: torch.dtype | None = None
        self.widths: frozenset[int] = frozenset()
        # Width -> the most rows a shard of that width may have.
        self.max_rows: dict[int, int] = {}
        self.disabled = not _eligible(
            "all-gather", _pcie_ipc_ag_rs_available, self.world_size, tune_group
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
    ) -> None:
        """Allocate the workspace and tune the `_tune_batches` row counts at
        every width."""
        if self.disabled or self.workspace is not None:
            return
        if max_shard_bytes is None:
            max_shard_bytes = _all_gather_max_shard_bytes(self.world_size)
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
        max_rows = {
            width: min(max(sizes), max_shard_numel // width) for width in widths
        }
        max_numel = max(rows * width for width, rows in max_rows.items())
        # FlashInfer tunes each width only at the batches that fit max_numel.
        batches = _tune_batches(max(max_rows.values()), sizes)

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
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        self.widths = frozenset(widths)
        self.max_rows = max_rows
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-gather for TP%d, widths=%s, "
            "dtype=%s, max rows per width=%s.",
            self.world_size,
            tuple(widths),
            dtype,
            tuple(max_rows.values()),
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

    def should_use(self, inp: torch.Tensor, out: torch.Tensor | None = None) -> bool:
        """Whether `inp`, a `[rows, width]` shard, has a tuned width and at
        most the rows tuned for it."""
        if self.disabled or self.workspace is None or inp.dim() != 2:
            return False
        width = self._workspace_width(inp)
        return bool(
            width is not None
            and inp.is_cuda
            and inp.is_contiguous()
            and 0 < inp.shape[0] <= self.max_rows.get(width, 0)
            and inp.data_ptr() % 16 == 0
            and (out is None or _valid_output_buffer(inp, out, self.world_size))
        )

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

    def destroy(self) -> None:
        if self.workspace is not None:
            self.workspace.destroy()
            self.workspace = None


def _tune_batches(max_rows: int, graph_batches: Sequence[int]) -> tuple[int, ...]:
    """The all-gather row counts to tune: the CUDA graph batches and a ladder
    (every count up to 8, then about 1.25x apart) up to `max_rows`."""
    batches = {rows for rows in graph_batches if rows <= max_rows}
    rows = 0
    while rows < max_rows:
        rows = min(max_rows, rows + 1 if rows < 8 else (5 * rows + 3) // 4)
        batches.add(rows)
    return tuple(sorted(batches))


def all_gather_widths(
    models: Iterable[torch.nn.Module],
    dtype: torch.dtype | None = None,
    *,
    include_dcp: bool = False,
    include_dcp_prefill: bool = True,
) -> set[int]:
    """Shard widths of the tensor-parallel (and optionally shared-DCP)
    all-gathers of the models' forward: vocabulary-parallel LM heads,
    gathering column-parallel linears, modules declaring `tp_all_gather_width`
    / `tp_all_gather_widths`, and (when `include_dcp`) `dcp_all_gather_widths`
    plus `MLADCPManager` query/LSE gathers.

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


def _dcp_shares_tp_pcie_ipc(tp_group: Any) -> bool:
    """Whether the DCP group shares TP's FlashInfer PCIe IPC workspaces."""
    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    dcp_group = parallel_state._DCP
    if dcp_group is None or dcp_group.world_size <= 1:
        return False
    tp_comm = tp_group.device_communicator
    dcp_comm = dcp_group.device_communicator
    if not isinstance(tp_comm, CudaCommunicator) or not isinstance(
        dcp_comm, CudaCommunicator
    ):
        return False
    return (
        tp_comm.fi_pcie_ipc_ag_comm is not None
        and dcp_comm.fi_pcie_ipc_ag_comm is tp_comm.fi_pcie_ipc_ag_comm
    ) or (
        tp_comm.fi_pcie_ipc_ar_comm is not None
        and dcp_comm.fi_pcie_ipc_ar_comm is tp_comm.fi_pcie_ipc_ar_comm
    )


def warmup_flashinfer_pcie_ipc(worker: "Worker") -> None:
    """Initialize the TP (and shared-DCP) PCIe IPC collectives before capture."""
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        flashinfer_autotune_root,
    )

    tp_group = get_tp_group()
    communicator = tp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator):
        return
    ar_comm = communicator.fi_pcie_ipc_ar_comm
    ag_comm = communicator.fi_pcie_ipc_ag_comm
    comms = [c for c in (ar_comm, ag_comm) if c is not None and not c.disabled]
    if not comms:
        return
    if worker.vllm_config.parallel_config.use_ubatching:
        logger.warning_once(
            "FlashInfer PCIe IPC collectives do not yet support DBO or "
            "multi-ubatch execution; falling back to other backends."
        )
        for comm in comms:
            comm.disabled = True
        return

    capture_sizes = worker.vllm_config.compilation_config.cudagraph_capture_sizes
    if not capture_sizes:
        return

    # The tuned launches depend on the GPUs, the group and the workspace, which
    # FlashInfer keys each entry by, not on the model configuration: one
    # directory per cache root, so a new release or configuration reuses them.
    tune_dir = flashinfer_autotune_root() / "pcie_ipc"
    tune_dir.mkdir(parents=True, exist_ok=True)
    ranks = "-".join(str(rank) for rank in tp_group.ranks)
    dtype = worker.model_config.dtype
    runner = worker.model_runner
    # The draft model of speculative decoding runs collectives too.
    draft = getattr(getattr(runner, "speculator", None), "model", None)
    models = [runner.model]
    if isinstance(draft, torch.nn.Module):
        models.append(draft)
    dcp_shares_tp = _dcp_shares_tp_pcie_ipc(tp_group)
    if ar_comm is not None:
        rs_widths = dcp_reduce_scatter_widths(models, dtype) if dcp_shares_tp else set()
        ar_comm.setup(
            hidden_dim=worker.model_config.get_hidden_size(),
            dtype=dtype,
            capture_sizes=capture_sizes,
            tune_cache=tune_dir / f"pcie_ipc_allreduce_tp_{ranks}.json",
            widths=all_reduce_widths(models),
            rs_widths=rs_widths,
        )
    if ag_comm is not None:
        from vllm.config import CUDAGraphMode

        cudagraph_mode = getattr(
            worker.vllm_config.compilation_config, "cudagraph_mode", None
        )
        include_dcp_prefill = cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        ag_comm.setup(
            widths=all_gather_widths(
                models,
                dtype,
                include_dcp=dcp_shares_tp,
                include_dcp_prefill=include_dcp_prefill,
            ),
            dtype=dtype,
            capture_sizes=capture_sizes,
            tune_cache=tune_dir / f"pcie_ipc_tp_allgather_{ranks}.json",
            max_shard_bytes=_all_gather_max_shard_bytes(
                ag_comm.world_size, include_dcp=dcp_shares_tp
            ),
        )
