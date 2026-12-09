# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The interface between collective backends and the selector."""

import enum
from contextlib import AbstractContextManager, nullcontext
from typing import NamedTuple, Protocol

import torch

from vllm.distributed.device_communicators.pcie_transport import TransportContext


class CollectiveOp(enum.Enum):
    ALL_REDUCE = "all_reduce"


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

    Backends wrap resources the communicator creates (NCCL communicators, IPC
    workspaces, copy-engine rings). Several backends may share one resource,
    such as the BF16 and INT8 codecs of a PCIe IPC workspace; exactly one of
    them owns it and forwards the lifecycle calls (`capture`, `suspend`,
    `resume`, `destroy`), the others keep the no-op defaults.
    """

    name: str
    """Stable identifier, used in logs and in the calibration cache."""
    lossy: bool
    """Changes the result's numerics, e.g. through an INT8 wire codec. Lossy
    backends compete only when the configuration allows lossy collectives."""
    deterministic: bool
    """Reduces in a fixed order whatever the message size, which
    batch-invariant execution requires."""

    def feasible(self, op: CollectiveOp, inp: torch.Tensor, regime: Regime) -> bool:
        """Whether `run(op, inp)` can execute under `regime`.

        Hard constraints only: dtype, layout, workspace capacity, stream and
        capture restrictions. Which feasible backend is fastest is for the
        selector to decide.
        """
        ...

    def run(self, op: CollectiveOp, inp: torch.Tensor) -> torch.Tensor:
        """Run `op` out of place on a tensor that `feasible` accepted."""
        ...

    def preferred_by_tables(
        self, op: CollectiveOp, inp: torch.Tensor, regime: Regime
    ) -> bool:
        """Whether the tuned tables and the startup per-point calibration
        curves route `inp` to this backend.

        The selector applies this rule, in registration order, to every call
        no validated cost model covers.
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

    def capture(self) -> AbstractContextManager[None]:
        """Context entered around CUDA graph capture, e.g. to register the
        captured buffers for IPC once capture ends."""
        return nullcontext()

    def suspend(self) -> None:
        """Release device memory for sleep mode; collective."""
        return None

    def resume(self) -> None:
        """Restore what `suspend` released; collective."""
        return None

    def destroy(self) -> None:
        """Release the backend's resources."""
        return None
