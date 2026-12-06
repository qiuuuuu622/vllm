# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graphs for DeepSeek-V4.1 encoder-only boundary-skip subgraphs.

On Decode (`dsv41_encoder_only_prefill`), boundary-skip steps skip L0..19 for
boundary-cached replay tokens and run:
- L0..19 ONLY on non-boundary (`full_rows`) tokens (Case 2 mixed step),
- L20..39 on all tokens (`N_dec + N_rep`, both Case 1 pure replay and Case 2
  mixed steps).

Running 20 layers eagerly on 8-GPU TP8 incurs 25-42 ms of Python dispatch
jitter and NCCL spin-wait across ranks. `BoundarySubgraphCudaGraphManager`
supports both:
- `CUDAGraphMode.PIECEWISE` via `BreakableCUDAGraphWrapper` (used by L20..39
  and by L0..19 whenever `full_rows` includes prefill or misses FULL buckets),
- `CUDAGraphMode.FULL_AND_PIECEWISE` (used by L0..19 so pure-decode mixed steps
  replay monolithic FULL CUDA graphs with zero Python attention graph breaks,
  while retaining PIECEWISE fallback for prefill/mixed `full_rows`).
"""

from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import replace
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.cudagraph_regimes import (
    collect_dispatch_breakpoints,
    collect_pre_capture_planners,
)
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


def boundary_decode_request_sizes(
    vllm_config: VllmConfig,
    capture_sizes: Sequence[int],
) -> list[int]:
    """Compute compact decode request-count capture sizes for FULL boundary
    subgraphs, bounded by both `capture_sizes` and the configured decode
    request-size cap."""
    max_num_seqs = vllm_config.scheduler_config.max_num_seqs
    cfg_sizes = vllm_config.compilation_config.decode_cudagraph_capture_request_sizes
    if cfg_sizes is not None:
        cfg_valid = sorted({s for s in cfg_sizes if 1 <= s <= max_num_seqs})
        if not cfg_valid:
            return []
        max_reqs = min(max_num_seqs, cfg_valid[-1], max(capture_sizes))
    else:
        cfg_valid = None
        max_reqs = min(max_num_seqs, max(capture_sizes))
    compact = [s for s in sorted(set(capture_sizes)) if s <= max_reqs]
    if not compact or compact[-1] != max_reqs:
        compact.append(max_reqs)
    if cfg_valid is not None and len(cfg_valid) <= len(compact):
        return [s for s in cfg_valid if s <= max_reqs]
    return compact


class BoundarySubgraphCudaGraphManager(CudaGraphManager):
    """CUDA graph manager for one boundary-skip subgraph (`PIECEWISE` or
    `FULL_AND_PIECEWISE`)."""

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
        cudagraph_mode: CUDAGraphMode = CUDAGraphMode.PIECEWISE,
        decode_query_lens: Mapping[int, int] | None = None,
        decode_request_sizes: Sequence[int] | None = None,
        varlen_decode: bool = False,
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
        has_full = cudagraph_mode.has_full_cudagraphs()
        resolved_decode_req_sizes: list[int] | None = None
        if has_full:
            resolved_decode_req_sizes = (
                sorted(
                    {
                        s
                        for s in decode_request_sizes
                        if 1 <= s <= scheduler.max_num_seqs
                    }
                )
                if decode_request_sizes is not None
                else boundary_decode_request_sizes(vllm_config, sizes)
            )
            if not resolved_decode_req_sizes:
                cudagraph_mode = (
                    CUDAGraphMode.PIECEWISE
                    if cudagraph_mode.has_piecewise_cudagraphs()
                    else CUDAGraphMode.NONE
                )
                has_full = False
        compilation.cudagraph_capture_sizes = sizes
        compilation.max_cudagraph_capture_size = max(sizes)
        compilation.prefill_cudagraph_capture_token_sizes = sizes
        if has_full:
            assert resolved_decode_req_sizes is not None
            compilation.decode_cudagraph_capture_request_sizes = (
                resolved_decode_req_sizes
            )
            compilation.max_decode_cudagraph_capture_requests = (
                resolved_decode_req_sizes[-1]
            )
            orig_max_decode_tokens = compilation.max_decode_cudagraph_capture_tokens
            compilation.max_decode_cudagraph_capture_tokens = (
                min(orig_max_decode_tokens, max(sizes))
                if orig_max_decode_tokens is not None
                else max(sizes)
            )
        sub_config = copy(vllm_config)
        sub_config.compilation_config = compilation
        resolved_query_lens = (
            dict(decode_query_lens)
            if decode_query_lens is not None
            else {1: scheduler.max_num_seqs}
        )
        super().__init__(
            sub_config,
            device,
            cudagraph_mode,
            resolved_query_lens,
            varlen_decode=varlen_decode and has_full,
            decode_request_sizes=resolved_decode_req_sizes,
        )
        self._owner = owner
        self._run_fn = run_fn
        self.device = device
        self.ubatch_idx = ubatch_idx
        self.label = label
        self.max_num_reqs = scheduler.max_num_seqs
        self.max_num_tokens = max(sizes)
        self.max_full_num_tokens = max(
            (d.num_tokens for d in self._capture_descs.get(CUDAGraphMode.FULL, ())),
            default=0,
        )
        self.capture_sizes: tuple[int, ...] = tuple(
            sorted(
                {
                    *sizes,
                    *(
                        d.num_tokens
                        for descs in self._capture_descs.values()
                        for d in descs
                    ),
                }
            )
        )
        self.breakable_cg_runner: BreakableCUDAGraphWrapper | None = (
            BreakableCUDAGraphWrapper(
                run_fn, sub_config, runtime_mode=CUDAGraphMode.PIECEWISE
            )
            if cudagraph_mode.has_piecewise_cudagraphs()
            else None
        )
        self._fill_values: tuple[int | float | bool, ...] = tuple(
            fill for _, _, fill in input_specs
        )
        self.input_buffers = [
            torch.full((self.max_num_tokens, *shape), fill, dtype=dtype, device=device)
            for shape, dtype, fill in input_specs
        ]
        # Persistent outputs for FULL CUDA graph capture/replay (allocated
        # lazily outside capture on the first FULL warmup pass).
        self.full_output_buffers: list[torch.Tensor] | None = None
        # Persistent metadata buffers read by captured kernels inside both
        # PIECEWISE and FULL graph segments (SWA/global attention, indexer,
        # ratio-2 compressor, and MoE padding mask; mirrors `_ReplayBatchBuffers`).
        self.is_padding = torch.ones(
            self.max_num_tokens, dtype=torch.bool, device=device
        )
        self.query_start_loc = torch.zeros(
            self.max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self.seq_lens = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)
        self.replay_start = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.prompt_lens: torch.Tensor | None = None
        self.block_tables: list[torch.Tensor | None] = []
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
        if (
            self.slot_mappings is None
            or self.slot_mappings.shape[0] != num_groups
            or self.slot_mappings.dtype != slot_mappings.dtype
        ):
            # Pad row stride to 16 int64 elements (128 bytes) so every group's
            # row starts 128-byte aligned (required by CuTe DSL compressor).
            padded_cols = round_up(self.max_num_tokens, 16)
            buf = torch.full(
                (num_groups, padded_cols),
                PAD_SLOT_ID,
                dtype=slot_mappings.dtype,
                device=self.device,
            )
            self.slot_mappings = buf[:, : self.max_num_tokens]
        out = self.slot_mappings[:, :num_padded]
        if num_actual > 0:
            out[:, :num_actual].copy_(slot_mappings)
        if num_actual < num_padded:
            out[:, num_actual:num_padded].fill_(PAD_SLOT_ID)
        return out

    def set_query_start_loc(
        self,
        query_start_loc: torch.Tensor,
        num_padded: int,
        *,
        num_reqs_padded: int | None = None,
    ) -> torch.Tensor:
        """Copy `query_start_loc` into the static buffer and repeat the terminal
        offset across trailing capture slots so extra request programs in
        captured kernels (e.g. `_fused_save_compress_norm_kernel`) exit with
        `start >= end`.

        When `num_reqs_padded` is provided (FULL mode), returns the padded
        `[num_reqs_padded + 1]` view; otherwise (PIECEWISE) returns the active
        `[num_reqs + 1]` view while still terminal-padding trailing capture
        slots in the backing buffer.
        """
        num_reqs = query_start_loc.shape[0] - 1
        pad_reqs = (
            min(num_padded, self.max_num_reqs)
            if num_reqs_padded is None
            else num_reqs_padded
        )
        assert 0 <= num_reqs <= pad_reqs <= self.max_num_reqs
        self.query_start_loc[: num_reqs + 1].copy_(query_start_loc)
        if num_reqs < pad_reqs:
            self.query_start_loc[num_reqs + 1 : pad_reqs + 1].copy_(
                self.query_start_loc[num_reqs : num_reqs + 1]
            )
        return self.query_start_loc[
            : (num_reqs if num_reqs_padded is None else pad_reqs) + 1
        ]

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

    def set_seq_lens(
        self, seq_lens: torch.Tensor, num_reqs_padded: int
    ) -> torch.Tensor:
        """Copy `seq_lens` into the static buffer and zero padded request slots."""
        num_actual = seq_lens.shape[0]
        assert 0 <= num_actual <= num_reqs_padded <= self.max_num_reqs
        out = self.seq_lens[:num_reqs_padded]
        if num_actual > 0:
            out[:num_actual].copy_(seq_lens)
        if num_actual < num_reqs_padded:
            out[num_actual:num_reqs_padded].zero_()
        return out

    def set_replay_start(
        self, replay_start: torch.Tensor, num_reqs_padded: int
    ) -> torch.Tensor:
        """Copy `replay_start` into the static buffer and zero padded slots."""
        num_actual = replay_start.shape[0]
        assert 0 <= num_actual <= num_reqs_padded <= self.max_num_reqs
        out = self.replay_start[:num_reqs_padded]
        if num_actual > 0:
            out[:num_actual].copy_(replay_start)
        if num_actual < num_reqs_padded:
            out[num_actual:num_reqs_padded].zero_()
        return out

    def set_prompt_lens(
        self, prompt_lens: torch.Tensor | None, num_reqs_padded: int
    ) -> torch.Tensor | None:
        """Copy `prompt_lens` (R-SWA) into the static buffer and zero padded slots."""
        if prompt_lens is None:
            return None
        num_actual = prompt_lens.shape[0]
        assert 0 <= num_actual <= num_reqs_padded <= self.max_num_reqs
        if (
            self.prompt_lens is None
            or self.prompt_lens.dtype != prompt_lens.dtype
            or self.prompt_lens.device != prompt_lens.device
        ):
            self.prompt_lens = torch.zeros(
                self.max_num_reqs,
                dtype=prompt_lens.dtype,
                device=prompt_lens.device,
            )
        out = self.prompt_lens[:num_reqs_padded]
        if num_actual > 0:
            out[:num_actual].copy_(prompt_lens)
        if num_actual < num_reqs_padded:
            out[num_actual:num_reqs_padded].zero_()
        return out

    def set_block_tables(
        self,
        block_tables: Sequence[torch.Tensor],
        num_reqs_padded: int,
        *,
        row_indices: torch.Tensor | None = None,
        active_groups: Sequence[bool] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Copy (or gather via `row_indices`) active per-group block tables into
        static `[max_num_reqs, max_blocks]` buffers and zero padded rows."""
        assert 0 <= num_reqs_padded <= self.max_num_reqs
        if len(self.block_tables) != len(block_tables):
            self.block_tables = [None] * len(block_tables)
        out: list[torch.Tensor] = []
        for idx, src in enumerate(block_tables):
            if active_groups is not None and not active_groups[idx]:
                out.append(src)
                continue
            buf = self.block_tables[idx]
            if buf is None or buf.shape[1] != src.shape[1] or buf.dtype != src.dtype:
                buf = torch.zeros(
                    (self.max_num_reqs, src.shape[1]),
                    dtype=src.dtype,
                    device=self.device,
                )
                self.block_tables[idx] = buf
            num_actual = (
                src.shape[0] if row_indices is None else int(row_indices.shape[0])
            )
            assert 0 <= num_actual <= num_reqs_padded
            view = buf[:num_reqs_padded]
            if num_actual > 0:
                if row_indices is None:
                    view[:num_actual].copy_(src)
                else:
                    torch.index_select(src, 0, row_indices, out=view[:num_actual])
            if num_actual < num_reqs_padded:
                view[num_actual:num_reqs_padded].zero_()
            out.append(view)
        return tuple(out)

    def _warmed_sizes(self) -> set[int]:
        per_label = self._warmed_sizes_by_owner.setdefault(self._owner, {})
        return per_label.setdefault(self.label, set())

    def _should_warmup_for_capture(self, desc: BatchExecutionDescriptor) -> bool:
        if desc.cg_mode == CUDAGraphMode.FULL:
            return (
                self.full_output_buffers is None
                or super()._should_warmup_for_capture(desc)
            )
        return desc.num_tokens not in self._warmed_sizes()

    def _on_warmup_for_capture_complete(self, desc: BatchExecutionDescriptor) -> None:
        if desc.cg_mode == CUDAGraphMode.FULL:
            super()._on_warmup_for_capture_complete(desc)
        else:
            self._warmed_sizes().add(desc.num_tokens)

    def release_graphs(self) -> None:
        """Drop only this subgraph manager's captured FULL and PIECEWISE graphs."""
        self.graphs.clear()
        self._warmed_full_regimes.clear()
        self._warmup_breakpoints = collect_dispatch_breakpoints(None, self.vllm_config)
        self._pre_capture_planners = collect_pre_capture_planners(
            None, self.vllm_config
        )
        self._pending_pre_capture_metadatas = ()
        self._graphs_captured = False
        if self.breakable_cg_runner is not None:
            self.breakable_cg_runner.clear_graphs()
        self._warmed_sizes().clear()
        self.full_output_buffers = None

    def _store_full_outputs(
        self, num_tokens: int, outputs: tuple[torch.Tensor, ...]
    ) -> None:
        if self.full_output_buffers is None:
            assert not (
                self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
            ), "FULL subgraph output buffers must be allocated outside capture."
            max_rows = max(self.max_full_num_tokens, num_tokens)
            self.full_output_buffers = [
                out.new_empty((max_rows, *out.shape[1:])) for out in outputs
            ]
        assert len(outputs) == len(self.full_output_buffers)
        for buf, out in zip(self.full_output_buffers, outputs):
            buf[:num_tokens].copy_(out)

    def capture_graphs(
        self,
        prepare: Callable[[BatchExecutionDescriptor], ForwardContext],
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Capture every configured graph descriptor on `stream` (shared pool)."""
        self.release_graphs()
        if self.cudagraph_mode:
            self.pool = current_platform.get_global_graph_pool()
            if self.breakable_cg_runner is not None:
                self.breakable_cg_runner.graph_pool = self.pool
        for buf, fill in zip(self.input_buffers, self._fill_values):
            buf.fill_(fill)

        def create_forward_fn(desc: BatchExecutionDescriptor):
            context = prepare(desc)
            attn_metadata = (
                context.attn_metadata
                if isinstance(context.attn_metadata, Mapping)
                else None
            )
            self._set_capture_attn_metadatas([(desc.num_tokens, attn_metadata)])
            inputs = [buf[: desc.num_tokens] for buf in self.input_buffers]

            def forward_fn(cg_mode: CUDAGraphMode) -> None:
                with override_forward_context(
                    replace(context, cudagraph_runtime_mode=cg_mode)
                ):
                    if desc.cg_mode == CUDAGraphMode.FULL:
                        outputs = self._run_fn(*inputs)
                        self._store_full_outputs(desc.num_tokens, outputs)
                    else:
                        assert self.breakable_cg_runner is not None
                        self.breakable_cg_runner(*inputs)

            return forward_fn

        owner_model = self._owner if isinstance(self._owner, nn.Module) else None
        self.capture(
            create_forward_fn,
            f"Capturing {self.label} CUDA graphs",
            stream,
            model=owner_model,
        )

    def run(
        self,
        inputs: Sequence[torch.Tensor],
        desc: BatchExecutionDescriptor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Copy `inputs` into static buffers, replay the FULL or PIECEWISE graph
        for the active step, and slice back to `num_rows`."""
        num_rows = inputs[0].shape[0]
        is_full = desc is not None and desc.cg_mode == CUDAGraphMode.FULL
        if is_full:
            assert desc is not None
            num_tokens = desc.num_tokens
        else:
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
        if is_full:
            assert desc is not None
            self.run_fullgraph(desc)
            assert self.full_output_buffers is not None
            return tuple(buf[:num_rows] for buf in self.full_output_buffers)
        assert self.breakable_cg_runner is not None
        outputs = self.breakable_cg_runner(
            *(buf[:num_tokens] for buf in self.input_buffers)
        )
        return tuple(out[:num_rows] for out in outputs)
