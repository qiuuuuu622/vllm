# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The interface between collective backends and the selector."""

import enum
from typing import NamedTuple, Protocol

import torch

from vllm.distributed.device_communicators.pcie_transport import TransportContext


class CollectiveOp(enum.Enum):
    ALL_REDUCE = "all_reduce"


ALL_REDUCE = CollectiveOp.ALL_REDUCE


class Regime(NamedTuple):
    """Execution conditions under which backends are timed and compared."""

    graph: bool
    """The call is captured into a CUDA graph rather than launched eagerly."""
    sm_contended: bool
    """Another micro-batch (dual-batch overlap) occupies the SMs meanwhile."""

    @classmethod
    def of(cls, inp: torch.Tensor) -> "Regime":
        return cls(
            graph=inp.is_cuda and torch.cuda.is_current_stream_capturing(),
            sm_contended=TransportContext.current()
            is TransportContext.SM_CONTENDED_DBO,
        )

    @property
    def transport_context(self) -> TransportContext:
        return (
            TransportContext.SM_CONTENDED_DBO
            if self.sm_contended
            else TransportContext.SM_FREE
        )

    def __str__(self) -> str:
        mode = "graph" if self.graph else "eager"
        return f"{mode}, SMs {'contended' if self.sm_contended else 'free'}"


class CollectiveBackend(Protocol):
    """One way of running collectives on a process group.

    Backends adapt resources the communicator creates (NCCL communicators, IPC
    workspaces, copy-engine rings) and leave their capture, sleep-mode and
    teardown handling to the communicator. A backend that changes numerics,
    such as an INT8 wire codec, exists only where its configuration opts in.
    """

    name: str
    """Stable identifier, used in logs and in the calibration cache."""
    deterministic: bool
    """Reduces in a fixed order whatever the message size, which
    batch-invariant execution requires."""
    upstream: bool
    """Upstream vLLM's dispatch chain in `CudaCommunicator` reaches this
    backend itself and keeps routing it outside a cost model."""

    def feasible(self, op: CollectiveOp, inp: torch.Tensor, regime: Regime) -> bool:
        """Whether `run(op, inp)` can execute under `regime`.

        Hard constraints only: dtype, layout, workspace capacity, stream and
        capture restrictions. Which feasible backend is fastest is for the
        selector to decide.
        """
        ...

    def run(self, op: CollectiveOp, inp: torch.Tensor) -> torch.Tensor | None:
        """Run `op` out of place on a tensor that `feasible` accepted.

        None means the backend failed at run time and leaves the call to
        upstream's dispatch chain, which ends in NCCL.
        """
        ...

    def preferred_by_tables(
        self, op: CollectiveOp, inp: torch.Tensor, regime: Regime
    ) -> bool:
        """Whether the tuned tables and the startup per-point calibration
        curves route `inp` to this backend.

        Upstream's chain applies its own rules to upstream's backends; the
        selector applies this one to the fork's backends, in registration
        order, for the calls that chain would hand to NCCL.
        """
        return True

    def breakpoints(self, op: CollectiveOp) -> tuple[int, ...]:
        """Message sizes in bytes at which the backend switches protocol
        internally; the cost model fits one segment on each side."""
        return ()

    def prepare(self, op: CollectiveOp, sample: torch.Tensor) -> None:
        """Allocate or resolve what `run(op, x)` needs for tensors shaped like
        `sample`, so that timing or capturing them sets nothing up.
        Collective over the group."""
        return None
