# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decoder-side SWA bounded replay: running the replay layers on their batch.

Once the last KV-source layer has written every row's KV, it and the layers past
it (which own only SWA KV) run on each request's last `window` rows only.
`DeepseekV41ModelState` prepares those rows as a sub-batch with attention
metadata and a forward context of its own, like a microbatch;
`DecoderReplayLayers` gathers the layer inputs by its rows, runs the layers
under that context and scatters the outputs back to batch rows. FULL graphs and
small PIECEWISE ones keep the layers on the whole batch; eager steps and larger
PIECEWISE graphs break out to the replay batch, which may run in a graph of its
own (decoder_replay_cudagraph.py). A token-parallel graph step runs its whole
hand-off, whose gathers follow the step's rows, in that break. Each microbatch
of a dual-batch-overlap step has a replay batch and graphs of its own, and
takes one hand-off in the layers whether they run in a graph or eagerly, so
microbatches stay in lockstep.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    in_piecewise_cudagraph,
    in_piecewise_cudagraph_capture_warmup,
    is_forward_context_available,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_handoff_slot


@dataclass(slots=True)
class ReplayBatch:
    """One forward's replay batch; `run_graph` is set when it runs in a graph."""

    rows: torch.Tensor
    forward_context: ForwardContext
    run_graph: Callable[..., tuple[torch.Tensor, ...]] | None = None
    num_padded: int | None = None
    # Token parallel: the first replay layer writes every row's KV from each
    # rank's shard, and only these rows gather (see `write_prefixes`).
    shard_write: bool = False
    # Per-rank owned row counts and shard width when row boundaries are exact
    # on CPU (no GPU-side adaptive resize); enables direct all_gatherv.
    shard_row_sizes: tuple[int, ...] | None = None
    shard_size: int = 0


class DecoderReplayLayers:
    """Runs the replay layers on the step's replay batch.

    `run_layers` takes a batch's layer inputs and returns its per-row outputs;
    `write_batch_kv` takes them too and writes the first replay layer's KV for
    every row. `metadata_prefixes` are the attention metadata keys the layers
    read, so the replay batch builds only those. `first_swa_prefix` keys the
    first replay layer's SWA metadata, built with the batch's window starts.
    `has_early_aux` tells whether layers before the replay layers capture aux
    hidden states, which the forward holds across the replay layers.
    `write_prefixes` are the metadata keys of the first replay layer's KV write.
    """

    def __init__(
        self,
        window: int,
        run_layers: Callable[..., tuple[torch.Tensor, ...]],
        write_batch_kv: Callable[..., None],
        metadata_prefixes: set[str],
        first_swa_prefix: str,
        has_early_aux: Callable[[], bool] = lambda: False,
        write_prefixes: frozenset[str] = frozenset(),
    ) -> None:
        self.window = window
        self.run_layers = run_layers
        self.write_batch_kv = write_batch_kv
        self.metadata_prefixes = metadata_prefixes
        self.first_swa_prefix = first_swa_prefix
        self.write_prefixes = write_prefixes
        self.has_early_aux = has_early_aux
        # Set by the model state every step per microbatch; None runs the
        # layers on the batch.
        self._replay_batches: dict[int, ReplayBatch | None] = {}
        # Set by the model state with replay graphs: PIECEWISE model graphs of
        # this many tokens or more break out to the replay batch.
        self.trim_threshold: int | None = None
        self._break_outputs: list[torch.Tensor] | None = None
        self._break_dirty_rows_buf: torch.Tensor | None = None
        self._break_dirty_num_rows: int = 0
        self._break_dirty_all: bool = False
        self._break_dirty_len: int = 0
        self._direct_scatter_active: bool = False
        self._direct_scattered: bool = False

    def _reset_break_dirty_state(self) -> None:
        self._break_dirty_rows_buf = None
        self._break_dirty_num_rows = 0
        self._break_dirty_all = False
        self._break_dirty_len = 0

    def __call__(
        self, hidden_states: torch.Tensor | MoEOutput, *states: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        if in_piecewise_cudagraph() and self.uses_replay_batch():
            # Outside the break, so a PIECEWISE graph captures it.
            self.write_batch_kv(hidden_states, *states)
            return self.run_in_graph_break(self._run, hidden_states, *states)
        if self._should_warm_write_batch_kv(*states):
            # Warm the write_batch_kv ops that PIECEWISE capture will record.
            self.write_batch_kv(hidden_states, *states)
        return self.run_eager(hidden_states, *states)

    def _should_warm_write_batch_kv(self, *states: torch.Tensor | None) -> bool:
        if self.replay_batch is not None or not in_piecewise_cudagraph_capture_warmup():
            return False
        batch_descriptor = (
            get_forward_context().batch_descriptor
            if is_forward_context_available()
            else None
        )
        if batch_descriptor is not None:
            num_tokens = batch_descriptor.num_tokens
        elif states and isinstance(states[0], torch.Tensor):
            num_tokens = states[0].shape[0]
        else:
            return False
        return self.graph_uses_replay_batch(num_tokens)

    def run_eager(
        self, hidden_states: torch.Tensor | MoEOutput, *states: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        """Run the layers on the replay batch, after its first layer writes
        every row's KV, or on the batch when none is set."""
        if self.replay_batch is not None:
            self.write_batch_kv(hidden_states, *states)
        with dbo_handoff_slot():
            return self._run(hidden_states, *states)

    @property
    def replay_batch(self) -> ReplayBatch | None:
        """The calling microbatch's replay batch."""
        return self._replay_batches.get(dbo_current_ubatch_id())

    @replay_batch.setter
    def replay_batch(self, batch: ReplayBatch | None) -> None:
        self.set_replay_batch(batch, dbo_current_ubatch_id())

    def set_replay_batch(self, batch: ReplayBatch | None, ubatch_idx: int = 0) -> None:
        self._replay_batches[ubatch_idx] = batch

    def get_replay_batch(self, ubatch_idx: int = 0) -> ReplayBatch | None:
        return self._replay_batches.get(ubatch_idx)

    def uses_replay_batch(self) -> bool:
        """Whether this forward uses the replay batch: in a PIECEWISE graph by its
        size, fixed at capture (no replay batch is set then); else if one is set."""
        if in_piecewise_cudagraph():
            batch_descriptor = get_forward_context().batch_descriptor
            assert batch_descriptor is not None
            return self.graph_uses_replay_batch(batch_descriptor.num_tokens)
        return self.replay_batch is not None

    def graph_uses_replay_batch(self, num_tokens: int) -> bool:
        """Whether a PIECEWISE graph of `num_tokens` breaks out to the replay
        batch; capture and the model state's runtime replay batch share it."""
        return self.trim_threshold is not None and num_tokens >= self.trim_threshold

    @eager_break_during_capture
    def run_in_graph_break(
        self,
        run: Callable[..., tuple[torch.Tensor, ...]],
        hidden_states: torch.Tensor | MoEOutput,
        *states: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        """A graph break running `run`, which returns the replay layers' batch
        rows: they land in fixed buffers the next segment reads."""
        if self._break_outputs is None:
            self._reset_break_dirty_state()
        use_direct = bool(envs.VLLM_DSV41_REPLAY_DIRECT_SCATTER)
        self._direct_scatter_active = use_direct
        self._direct_scattered = False
        try:
            outputs = run(hidden_states, *states)
        finally:
            self._direct_scatter_active = False
        if self._direct_scattered:
            self._direct_scattered = False
            return outputs
        if self._break_outputs is None:
            # Sized by the first call: the largest model graph is captured first.
            self._break_outputs = [
                torch.zeros_like(out) if use_direct else torch.empty_like(out)
                for out in outputs
            ]
            if use_direct and outputs:
                self._break_dirty_rows_buf = torch.empty(
                    outputs[0].shape[0],
                    dtype=torch.int64,
                    device=outputs[0].device,
                )
        result = tuple(
            buf[: out.shape[0]].copy_(out)
            for buf, out in zip(self._break_outputs, outputs)
        )
        if use_direct and outputs:
            # If earlier trimmed steps left rows dirty beyond this call's slice,
            # widen the full-zero bound to the full buffer capacity.
            dirty_len = (
                self._break_outputs[0].shape[0]
                if self._break_dirty_num_rows > 0
                else int(outputs[0].shape[0])
            )
            self._break_dirty_all = True
            self._break_dirty_len = max(self._break_dirty_len, dirty_len)
            self._break_dirty_num_rows = 0
        return result

    def _run(
        self, hidden_states: torch.Tensor | MoEOutput, *states: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        replay_batch = self.replay_batch
        if replay_batch is None:
            return self.run_layers(hidden_states, *states)
        # The layer before the replay layers finalizes its own MoE.
        assert isinstance(hidden_states, torch.Tensor)
        rows = replay_batch.rows
        inputs = (hidden_states, *states)
        if replay_batch.run_graph is not None:
            with override_forward_context(replay_batch.forward_context):
                row_outputs = replay_batch.run_graph(inputs, rows)
            return self._scatter(row_outputs, hidden_states.shape[0])
        row_inputs = [None if t is None else t.index_select(0, rows) for t in inputs]
        return self._run_rows(row_inputs, hidden_states.shape[0])

    def run_rows(
        self, row_inputs: list[torch.Tensor | None], num_tokens: int
    ) -> tuple[torch.Tensor, ...]:
        """Run the replay batch on its rows' layer inputs; returns batch rows."""
        with dbo_handoff_slot():
            return self._run_rows(row_inputs, num_tokens)

    def _run_rows(
        self, row_inputs: list[torch.Tensor | None], num_tokens: int
    ) -> tuple[torch.Tensor, ...]:
        replay_batch = self.replay_batch
        assert replay_batch is not None
        if replay_batch.run_graph is not None:
            with override_forward_context(replay_batch.forward_context):
                row_outputs = replay_batch.run_graph(row_inputs)
            return self._scatter(row_outputs, num_tokens)
        if replay_batch.num_padded is not None:
            padding = replay_batch.num_padded - replay_batch.rows.numel()
            if padding > 0:
                row_inputs = [
                    None
                    if t is None
                    else torch.cat((t, t.new_zeros((padding, *t.shape[1:]))))
                    for t in row_inputs
                ]
        with override_forward_context(replay_batch.forward_context):
            row_outputs = self.run_layers(*row_inputs)
        return self._scatter(row_outputs, num_tokens)

    def _try_direct_scatter(
        self,
        row_outputs: tuple[torch.Tensor, ...],
        rows: torch.Tensor,
        num_tokens: int,
    ) -> tuple[torch.Tensor, ...] | None:
        if rows.dtype != torch.int64:
            return None
        if self._break_outputs is None:
            self._reset_break_dirty_state()
            self._break_outputs = [
                out.new_zeros((num_tokens, *out.shape[1:])) for out in row_outputs
            ]
            self._break_dirty_rows_buf = torch.empty(
                num_tokens, dtype=torch.int64, device=rows.device
            )
        else:
            if len(self._break_outputs) != len(row_outputs):
                return None
            for buf, out in zip(self._break_outputs, row_outputs):
                if (
                    buf.shape[0] < num_tokens
                    or buf.shape[1:] != out.shape[1:]
                    or buf.dtype != out.dtype
                    or buf.device != out.device
                ):
                    return None
            buf_cap = self._break_outputs[0].shape[0]
            if self._break_dirty_rows_buf is None:
                self._break_dirty_rows_buf = torch.empty(
                    buf_cap, dtype=torch.int64, device=rows.device
                )
                self._break_dirty_all = True
                self._break_dirty_len = buf_cap
                self._break_dirty_num_rows = 0
            if self._break_dirty_all:
                dirty_end = (
                    self._break_dirty_len if self._break_dirty_len > 0 else buf_cap
                )
                for buf in self._break_outputs:
                    buf[:dirty_end].zero_()
                self._break_dirty_all = False
                self._break_dirty_len = 0
            elif self._break_dirty_num_rows > 0:
                prev_n = self._break_dirty_num_rows
                if prev_n * 2 >= buf_cap:
                    for buf in self._break_outputs:
                        buf.zero_()
                else:
                    prev_rows = self._break_dirty_rows_buf[:prev_n]
                    for buf in self._break_outputs:
                        buf.index_fill_(0, prev_rows, 0)
                self._break_dirty_num_rows = 0

        n_rows = int(rows.numel())
        if n_rows > 0:
            for buf, out in zip(self._break_outputs, row_outputs):
                buf.index_copy_(0, rows, out[:n_rows])
            if (
                self._break_dirty_rows_buf is not None
                and self._break_dirty_rows_buf.device == rows.device
                and n_rows <= self._break_dirty_rows_buf.shape[0]
            ):
                self._break_dirty_rows_buf[:n_rows].copy_(rows)
                self._break_dirty_num_rows = n_rows
            else:
                self._break_dirty_all = True
                self._break_dirty_len = num_tokens
        else:
            self._break_dirty_num_rows = 0

        return tuple(buf[:num_tokens] for buf in self._break_outputs)

    def _scatter(
        self, row_outputs: tuple[torch.Tensor, ...], num_tokens: int
    ) -> tuple[torch.Tensor, ...]:
        # The trimmed rows' outputs stay zero; nothing reads them.
        replay_batch = self.replay_batch
        assert replay_batch is not None
        rows = replay_batch.rows
        if self._direct_scatter_active and row_outputs:
            scattered = self._try_direct_scatter(row_outputs, rows, num_tokens)
            if scattered is not None:
                self._direct_scattered = True
                return scattered
        return tuple(
            out.new_zeros((num_tokens, *out.shape[1:])).index_copy_(
                0, rows, out[: rows.numel()]
            )
            for out in row_outputs
        )
