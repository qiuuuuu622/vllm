# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCIe copy-engine ring: BF16 reduce-scatter / all-gather and block-INT8 all-reduce."""

from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

# Above the default compute priority: every ring step needs SMs for its flag and
# reduce kernels, and at equal priority a compute grid that fills the register
# file (SM120 sparse MLA prefill) holds them until it drains.
_RING_STREAM_PRIORITY = -1


class PcieDmaRing:
    """Prepared FlashInfer B12X DMA transport for large BF16 collectives.

    Dim-0 reduce-scatter and all-gather keep BF16 on the wire; all-reduce sends
    its all-gather half as block INT8. A zero minimum disables that use.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        all_reduce_min_bytes: int,
        sharded_min_bytes: int,
        max_bytes: int,
        replay_numels: Sequence[int] = (),
        shard_numels: Sequence[int] = (),
    ):
        self.disabled = True
        self.world_size = dist.get_world_size(group)
        self.all_reduce_min_bytes = all_reduce_min_bytes
        self.sharded_min_bytes = sharded_min_bytes
        self.max_numel = max_bytes // 2
        self.runtime = None
        self._small_replay_numels: frozenset[int] = frozenset()
        enabled = [b for b in (all_reduce_min_bytes, sharded_min_bytes) if b > 0]
        if not enabled or min(enabled) > max_bytes:
            return
        min_bytes = min(enabled)
        try:
            from b12x.comm import pcie
            from b12x.comm.pcie._dma_preparation import prepared_call
            from b12x.comm.pcie.pcie_dma import (
                FP8_QUANT_BLOCK,
                SUPPORTED_WORLD_SIZES,
            )
            from b12x.preparation import PreparationSession
        except ImportError as e:
            logger.warning("PCIe DMA ring requires FlashInfer B12X: %s", e)
            return
        if self.world_size not in SUPPORTED_WORLD_SIZES or not pcie.is_supported(
            device
        ):
            logger.warning("PCIe DMA ring is unavailable for this GPU group")
            return

        self.device = device
        self.alignment = self.world_size * FP8_QUANT_BLOCK
        self.runtime = pcie.DmaAllReduce(
            exchange_group=group,
            device=device,
            max_bytes=max_bytes,
            fp8="i8" if all_reduce_min_bytes > 0 else None,
            stream_priority=_RING_STREAM_PRIORITY,
        )
        self.session = PreparationSession(device=device, autotune=False)
        query = pcie.query_from_runtime(
            self.runtime, surface="DmaAllReduce.all_reduce", call={}
        )
        self.plan = pcie.plan(query, runtime=self.runtime)
        prime = torch.zeros(self.alignment, dtype=torch.bfloat16, device=device)
        prime_out = torch.empty_like(prime)
        self.prepared = self.session.prepare(
            (
                self.plan.request(
                    name="pcie_dma_ring",
                    prepare_call=lambda state: prepared_call(
                        state, inp=prime, out=prime_out
                    ),
                ),
            )
        )
        self.runtime.min_bytes = min_bytes
        exact_sizes = tuple(
            n
            for n in replay_numels
            if all_reduce_min_bytes > 0
            and all_reduce_min_bytes <= n * 2 <= max_bytes
            and n % self.alignment == 0
        )
        # Exact capacities preserve the native ring's reduction order.
        self._small_replay_numels = frozenset(
            n for n in exact_sizes if n * 2 <= (40 << 20)
        )
        # Dim-0 reduce-scatter and all-gather replay one graph per covering
        # shard capacity instead of launching every ring step from the host.
        shard_sizes = tuple(
            n
            for n in shard_numels
            if sharded_min_bytes > 0
            and sharded_min_bytes <= n * self.world_size * 2 <= max_bytes
            and n % 8 == 0
        )
        with self.session.capture():
            self.runtime.prepare_eager_replay(
                torch.bfloat16, plan=self.plan, extra_elements=exact_sizes
            )
            if shard_sizes:
                self.runtime.prepare_sharded_replay(
                    torch.bfloat16, plan=self.plan, shard_elements=shard_sizes
                )
        torch.accelerator.synchronize(device)
        self.stream = torch.cuda.Stream(device=device, priority=_RING_STREAM_PRIORITY)
        self.disabled = False
        logger.info_once(
            "PCIe DMA ring ready: INT8 all-reduce >= %d MiB, BF16 reduce-scatter / "
            "all-gather >= %d MiB (0 = off)",
            all_reduce_min_bytes >> 20,
            sharded_min_bytes >> 20,
        )

    def should_use(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and inp.dtype == torch.bfloat16
            and inp.device == self.device
            and inp.is_contiguous()
            and 0 < self.all_reduce_min_bytes <= inp.nbytes <= self.max_numel * 2
            and inp.numel() % self.alignment == 0
        )

    def all_reduce(
        self, inp: torch.Tensor, *, use_eager_replay: bool = True
    ) -> torch.Tensor:
        assert self.runtime is not None
        current = torch.accelerator.current_stream(self.device)
        eager = not torch.cuda.is_current_stream_capturing()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            out = self.runtime.all_reduce(
                inp, plan=self.plan, use_eager_replay=use_eager_replay
            )
            if eager:
                inp.record_stream(self.stream)
        current.wait_stream(self.stream)
        if eager:
            out.record_stream(current)
        return out

    def should_use_sharded(self, inp: torch.Tensor, full_numel: int) -> bool:
        """Whether a dim-0 reduce-scatter or all-gather of `full_numel`
        gathered values runs on the ring."""
        return (
            not self.disabled
            and inp.dtype == torch.bfloat16
            and inp.device == self.device
            and inp.is_contiguous()
            and 0 < self.sharded_min_bytes <= full_numel * 2 <= self.max_numel * 2
            and full_numel % (self.world_size * 8) == 0
        )

    def reduce_scatter(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """BF16 dim-0 reduce-scatter."""
        assert self.runtime is not None
        if out is None:
            out = inp.new_empty((inp.shape[0] // self.world_size, *inp.shape[1:]))
        return self._run_sharded(self.runtime.reduce_scatter, inp, out)

    def all_gather(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """BF16 dim-0 all-gather."""
        assert self.runtime is not None
        if out is None:
            out = inp.new_empty((inp.shape[0] * self.world_size, *inp.shape[1:]))
        return self._run_sharded(self.runtime.all_gather, inp, out)

    def _run_sharded(self, op, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        # On the caller's stream: under DBO that is the comm stream, which already
        # runs above compute priority. A side stream would need record_stream on
        # every eager hand-off tensor, and with the host running ahead each freed
        # block then waits for the ring, growing the reserved pool by gigabytes.
        op(inp, plan=self.plan, out=out)
        return out

    def should_use_eager_replay(self, inp: torch.Tensor) -> bool:
        return inp.numel() in self._small_replay_numels

    def destroy(self) -> None:
        if self.runtime is not None:
            self.stream.synchronize()
            self.runtime.close()
            self.prepared.close()
            self.session.close()
            self.runtime = None
        self.disabled = True
