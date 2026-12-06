# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PIECEWISE CUDA graphs for DeepSeek-V4.1 encoder-only boundary-skip subgraphs.

On Decode (`dsv41_encoder_only_prefill`), boundary-skip steps skip L0..19 for
boundary-cached replay tokens and run:
- L0..19 ONLY on non-boundary (`full_rows`) decode tokens (Case 2 mixed step),
- L20..39 on all tokens (`N_dec + N_rep`, both Case 1 pure replay and Case 2
  mixed steps).

Running 20 layers eagerly on 8-GPU TP8 incurs 25-42 ms of Python dispatch
jitter and NCCL spin-wait across ranks. Capturing each 20-layer subgraph in a
`BreakableCUDAGraphWrapper` sharing the model graphs' capture pool keeps both
subgraphs on PIECEWISE CUDA graphs (zero eager dispatch, zero extra graph-pool
VRAM) while pure-decode steps remain untouched on FULL CUDA graphs.
"""

from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import replace
from weakref import WeakKeyDictionary

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.ubatching import dbo_wait_comm_stream

# Tight buckets preserve fast PCIe IPC AllReduce across small and mixed
# decode+replay steps on PRO 6000 (stride 16 on 64..256, stride 32 on
# 256..384) while avoiding over-padding around 160 / 192 / 256 / 288 rows.
_SMALL_SUBGRAPH_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    80,
    96,
    112,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
    288,
    320,
    352,
    384,
    512,
)


def boundary_subgraph_capture_sizes(max_tokens: int, *, window: int = 128) -> list[int]:
    """Compute sorted PIECEWISE capture sizes up to `max_tokens`."""
    assert max_tokens >= 1
    sizes = [s for s in _SMALL_SUBGRAPH_SIZES if s <= max_tokens]
    step = max(window, 128)
    s = 512 + step
    while s < max_tokens:
        sizes.append(s)
        s += max(step, 1 << max(s.bit_length() - 3, 0))
    if not sizes or sizes[-1] != max_tokens:
        sizes.append(max_tokens)
    return sorted(set(sizes))


class BoundarySubgraphCudaGraphManager(CudaGraphManager):
    """Breakable PIECEWISE CUDA graph manager for one boundary-skip subgraph."""

    _warmed_sizes_by_owner: WeakKeyDictionary[object, dict[str, set[int]]] = (
        WeakKeyDictionary()
    )

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        owner: object,
        run_fn: Callable[..., tuple[torch.Tensor, ...]],
        capture_sizes: Sequence[int],
        input_specs: Sequence[tuple[tuple[int, ...], torch.dtype, int | float | bool]],
        *,
        ubatch_idx: int = 0,
        label: str = "boundary subgraph",
    ) -> None:
        sizes = sorted(set(capture_sizes))
        assert sizes and sizes[0] >= 1
        compilation = copy(vllm_config.compilation_config)
        scheduler = vllm_config.scheduler_config
        if max(sizes) > scheduler.max_num_batched_tokens:
            raise ValueError(
                f"{label} capture size {max(sizes)} exceeds "
                f"max_num_batched_tokens ({scheduler.max_num_batched_tokens})."
            )
        compilation.cudagraph_capture_sizes = sizes
        compilation.max_cudagraph_capture_size = max(sizes)
        compilation.prefill_cudagraph_capture_token_sizes = sizes
        sub_config = copy(vllm_config)
        sub_config.compilation_config = compilation
        super().__init__(
            sub_config, device, CUDAGraphMode.PIECEWISE, {1: scheduler.max_num_seqs}
        )
        self._owner = owner
        self.device = device
        self.ubatch_idx = ubatch_idx
        self.label = label
        self.max_num_reqs = scheduler.max_num_seqs
        self.max_num_tokens = max(sizes)
        self.capture_sizes: tuple[int, ...] = tuple(sizes)
        self.breakable_cg_runner: BreakableCUDAGraphWrapper = BreakableCUDAGraphWrapper(
            run_fn, sub_config, runtime_mode=CUDAGraphMode.PIECEWISE
        )
        self._fill_values: tuple[int | float | bool, ...] = tuple(
            fill for _, _, fill in input_specs
        )
        self.input_buffers = [
            torch.full((self.max_num_tokens, *shape), fill, dtype=dtype, device=device)
            for shape, dtype, fill in input_specs
        ]
        # Persistent metadata buffers read by captured kernels inside PIECEWISE
        # graph segments (SWA KV insert, ratio-2 compressor, global KV/indexer K
        # insert, and MoE padding mask; mirrors `_ReplayBatchBuffers`).
        self.is_padding = torch.ones(
            self.max_num_tokens, dtype=torch.bool, device=device
        )
        self.query_start_loc = torch.zeros(
            self.max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self.slot_mappings: torch.Tensor | None = None

    def set_padding_mask(self, num_real: int, num_padded: int) -> torch.Tensor:
        """Fill and return the static `is_padding` slice for capture/replay."""
        assert 0 <= num_real <= num_padded <= self.max_num_tokens
        mask = self.is_padding[:num_padded]
        if num_real > 0:
            mask[:num_real].fill_(False)
        if num_real < num_padded:
            mask[num_real:].fill_(True)
        return mask

    def set_slot_mappings(
        self, slot_mappings: torch.Tensor, num_padded: int
    ) -> torch.Tensor:
        """Copy `slot_mappings` into the static `[num_groups, max_num_tokens]`
        buffer and fill padding slots with `PAD_SLOT_ID`."""
        num_groups, num_actual = slot_mappings.shape
        assert 0 <= num_actual <= num_padded <= self.max_num_tokens
        if self.slot_mappings is None or self.slot_mappings.shape[0] != num_groups:
            self.slot_mappings = torch.full(
                (num_groups, self.max_num_tokens),
                PAD_SLOT_ID,
                dtype=slot_mappings.dtype,
                device=self.device,
            )
        out = self.slot_mappings[:, :num_padded]
        if num_actual > 0:
            out[:, :num_actual].copy_(slot_mappings)
        if num_actual < num_padded:
            out[:, num_actual:num_padded].fill_(PAD_SLOT_ID)
        return out

    def set_query_start_loc(
        self, query_start_loc: torch.Tensor, num_padded: int
    ) -> torch.Tensor:
        """Copy `query_start_loc` into the static buffer and repeat the terminal
        offset across trailing capture slots so extra request programs in
        captured kernels (e.g. `_fused_save_compress_norm_kernel`) exit with
        `start >= end`."""
        num_reqs = query_start_loc.shape[0] - 1
        capture_num_reqs = min(num_padded, self.max_num_reqs)
        assert 0 <= num_reqs <= capture_num_reqs <= self.max_num_reqs
        self.query_start_loc[: num_reqs + 1].copy_(query_start_loc)
        if num_reqs < capture_num_reqs:
            self.query_start_loc[num_reqs + 1 : capture_num_reqs + 1].copy_(
                self.query_start_loc[num_reqs : num_reqs + 1]
            )
        return self.query_start_loc[: num_reqs + 1]

    def set_positions(self, positions: torch.Tensor, num_padded: int) -> torch.Tensor:
        """Copy `positions` into the static buffer and zero padding entries."""
        num_actual = positions.shape[0]
        assert 0 <= num_actual <= num_padded <= self.max_num_tokens
        out = self.positions[:num_padded]
        if num_actual > 0:
            out[:num_actual].copy_(positions)
        if num_actual < num_padded:
            out[num_actual:num_padded].zero_()
        return out

    def _warmed_sizes(self) -> set[int]:
        per_label = self._warmed_sizes_by_owner.setdefault(self._owner, {})
        return per_label.setdefault(self.label, set())

    def _should_warmup_for_capture(self, desc: BatchExecutionDescriptor) -> bool:
        return desc.num_tokens not in self._warmed_sizes()

    def _on_warmup_for_capture_complete(self, desc: BatchExecutionDescriptor) -> None:
        self._warmed_sizes().add(desc.num_tokens)

    def release_graphs(self) -> None:
        super().release_graphs()
        self._warmed_sizes().clear()

    def capture_graphs(
        self,
        prepare: Callable[[BatchExecutionDescriptor], ForwardContext],
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Capture every configured token count on `stream` (shared capture pool)."""

        def create_forward_fn(desc: BatchExecutionDescriptor):
            context = prepare(desc)
            inputs = [buf[: desc.num_tokens] for buf in self.input_buffers]

            def forward_fn(cg_mode: CUDAGraphMode) -> None:
                with override_forward_context(
                    replace(context, cudagraph_runtime_mode=cg_mode)
                ):
                    self.breakable_cg_runner(*inputs)

            return forward_fn

        self.capture(create_forward_fn, f"Capturing {self.label} CUDA graphs", stream)

    def run(self, inputs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Copy `inputs` into static buffers, replay the PIECEWISE graph for the
        active `ForwardContext.batch_descriptor`, and slice back to `num_rows`."""
        num_rows = inputs[0].shape[0]
        batch_descriptor = get_forward_context().batch_descriptor
        assert batch_descriptor is not None
        num_tokens = batch_descriptor.num_tokens
        assert len(inputs) == len(self.input_buffers), (
            f"{self.label} expected {len(self.input_buffers)} inputs, got {len(inputs)}"
        )
        for buf, tensor, fill in zip(self.input_buffers, inputs, self._fill_values):
            buf[:num_rows].copy_(tensor)
            if num_rows < num_tokens:
                buf[num_rows:num_tokens].fill_(fill)
        dbo_wait_comm_stream()
        outputs = self.breakable_cg_runner(
            *(buf[:num_tokens] for buf in self.input_buffers)
        )
        return tuple(out[:num_rows] for out in outputs)
