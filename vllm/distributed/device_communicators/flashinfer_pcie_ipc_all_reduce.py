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
# Largest rank-local shard the tensor-parallel all-gather is tuned for and
# takes. Larger gathers are bandwidth-bound, and tuning time grows with it.
_ALL_GATHER_MAX_SHARD_BYTES = 2 << 20
# Largest all-reduce input, by TP size, the all-reduce takes; larger ones go to
# the next backend (NCCL). RTX PRO 6000 TP8, BF16 [rows, 5120] in graph replay:
# 90 vs 95 us at 144 rows, 129 vs 116 us at 192 and 323 vs 179 us at 384.
_ALL_REDUCE_MAX_BYTES = {8: 3 << 19}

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
        if self.ag_rs_requested:
            self._setup_all_gather_reduce_scatter(batches, tune_cache)
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-reduce for TP%d, widths=%s, "
            "dtype=%s, max_tokens=%d.",
            self.world_size,
            tuple(sorted(self.widths)),
            dtype,
            batches[-1],
        )

    def _setup_all_gather_reduce_scatter(
        self, batches: Sequence[int], tune_cache: Path
    ) -> None:
        """Workspaces for the sequence-parallel hand-offs of graph-sized steps.

        A step of `batch` tokens moves `cdiv(batch, world_size)` rows per rank,
        the all-gather input and the reduce-scatter output alike.
        """
        if not _pcie_ipc_ag_rs_available:
            logger.warning_once(
                "FlashInfer PCIe IPC all-gather/reduce-scatter was requested but "
                "this FlashInfer build does not provide them; using NCCL."
            )
            return
        rows = tuple(sorted({cdiv(batch, self.world_size) for batch in batches}))
        for attr, cls, collective in (
            ("ag_workspace", flashinfer_comm.PcieIpcAllGatherWorkspace, "allgather"),
            (
                "rs_workspace",
                flashinfer_comm.PcieIpcReduceScatterWorkspace,
                "reducescatter",
            ),
        ):
            cache = str(
                tune_cache.with_name(tune_cache.name.replace("allreduce", collective))
            )
            workspace = cls(
                group=self.group,
                max_numel=rows[-1] * self.hidden_dim,
                dtype=self.dtype,
                tune_batches=rows,
                tune_cache=cache,
            )
            setattr(self, attr, workspace)
            torch.accelerator.synchronize(self.device)
            workspace.rebind_stream()
            workspace.tune([self.hidden_dim], cache=cache)
            torch.accelerator.synchronize(self.device)
            workspace.rebind_stream()
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-gather/reduce-scatter for TP%d, "
            "up to %d rows per rank.",
            self.world_size,
            rows[-1],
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

    def should_use_all_gather(self, inp: torch.Tensor) -> bool:
        workspace = self.ag_workspace
        return bool(
            workspace is not None and self._accepts(inp) and workspace.supports(inp)
        )

    def all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.ag_workspace is not None
        return self.ag_workspace.all_gather(inp)

    def should_use_reduce_scatter(self, inp: torch.Tensor) -> bool:
        workspace = self.rs_workspace
        return bool(
            workspace is not None
            and self._accepts(inp)
            and inp.shape[0] % self.world_size == 0
            and workspace.supports(inp)
        )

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
    ) -> None:
        """Allocate the workspace and tune the `_tune_batches` row counts at
        every width."""
        if self.disabled or self.workspace is not None:
            return
        widths = sorted({int(w) for w in widths if w * dtype.itemsize % 16 == 0})
        sizes = [int(size) for size in capture_sizes if size > 0]
        if dtype not in _SUPPORTED_DTYPES or not widths or not sizes:
            self.disabled = True
            return
        widest_rows = min(
            max(sizes), _ALL_GATHER_MAX_SHARD_BYTES // (widths[-1] * dtype.itemsize)
        )
        if widest_rows < 1:
            self.disabled = True
            return
        max_numel = widest_rows * widths[-1]
        max_rows = {width: min(max(sizes), max_numel // width) for width in widths}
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
        if self.dtype is None:
            return None
        if inp.dtype == self.dtype:
            return inp.shape[1]
        row_bytes = inp.shape[1] * inp.dtype.itemsize
        if row_bytes % self.dtype.itemsize:
            return None
        return row_bytes // self.dtype.itemsize

    def should_use(self, inp: torch.Tensor) -> bool:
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
        )

    def all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        """The `[world_size * rows, width]` rank-major gather of `inp`."""
        assert self.workspace is not None and self.dtype is not None
        shard = inp.view(self.dtype)
        config = self.workspace.tuned_launch_config(shard)
        return self.workspace.all_gather(shard, config=config).view(inp.dtype)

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
    models: Iterable[torch.nn.Module], dtype: torch.dtype | None = None
) -> set[int]:
    """Shard widths of the tensor-parallel all-gathers of the models' forward:
    their vocabulary-parallel LM heads, gathering column-parallel linears and
    the `tp_all_gather_width` of modules that gather their own shards.

    A module whose shards have another element type than `dtype` names it in
    `tp_all_gather_dtype`; its width is converted to `dtype` elements."""
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    widths = set()
    for module in (m for model in models for m in model.modules()):
        if isinstance(module, ParallelLMHead) and module.tp_size > 1:
            widths.add(module.num_embeddings_per_partition)
        elif (
            isinstance(module, ColumnParallelLinear)
            and module.gather_output
            and module.tp_size > 1
        ):
            widths.add(module.output_size_per_partition)
        elif getattr(module, "tp_all_gather_width", None):
            width = module.tp_all_gather_width
            payload = getattr(module, "tp_all_gather_dtype", None)
            if payload is not None and dtype is not None and payload != dtype:
                row_bytes = width * payload.itemsize
                if row_bytes % dtype.itemsize:
                    continue
                width = row_bytes // dtype.itemsize
            widths.add(width)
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


def warmup_flashinfer_pcie_ipc(worker: "Worker") -> None:
    """Initialize the TP PCIe IPC collectives immediately before graph capture."""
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
    if ar_comm is not None:
        ar_comm.setup(
            hidden_dim=worker.model_config.get_hidden_size(),
            dtype=dtype,
            capture_sizes=capture_sizes,
            tune_cache=tune_dir / f"pcie_ipc_allreduce_tp_{ranks}.json",
            widths=all_reduce_widths(models),
        )
    if ag_comm is not None:
        ag_comm.setup(
            widths=all_gather_widths(models, dtype),
            dtype=dtype,
            capture_sizes=capture_sizes,
            tune_cache=tune_dir / f"pcie_ipc_tp_allgather_{ranks}.json",
        )
