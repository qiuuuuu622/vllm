# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Kimi-K3 deferred RecoverSSM support (pure Triton commit/flush + PyTorch).

Reuses the pure-Triton plan/compaction/state-commit kernels from
`vllm.models.kimi_k3.nvidia.ops.recoverssm` and
`vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.kernels` with zero
CuTeDSL dependency.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
    KDARecoverSSMCommitContext,
    KDARecoverSSMRecords,
    _commit_kda_state_kernel,
    _compact_conv_state_kernel,
    _prepare_commit_plan_kernel,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.kernels import (
    _defer_commit_kernel,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState
from vllm.v1.worker.utils import AttentionGroup, groups_with_metadata_builders


def allocate_records(
    max_num_reqs: int,
    num_heads: int,
    spec_query_len: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> KDARecoverSSMRecords:
    """Allocate per-layer RecoverSSM verify records with row -1 as scratch.

    Both the fused deferred FlyDSL kernel (which guards on ``rec >= 0``) and
    the Triton fallback verify kernel (which writes ``record_row = -1`` to row
    -1 during CUDA-graph capture) can safely consume these views.
    """
    shape = (1 + max_num_reqs, num_heads, spec_query_len)
    return KDARecoverSSMRecords(
        torch.empty((*shape, head_dim), dtype=torch.float32, device=device)[1:],
        torch.empty((*shape, 2 * head_dim), dtype=dtype, device=device)[1:],
    )


@triton.jit
def _prepare_rocm_flush_plan_kernel(
    state_indices_ptr,
    record_rows_ptr,
    pending_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_state_indices,
    SPEC_QUERY_LEN: tl.constexpr,
):
    """Build an in-place flush plan from ``pending[record_rows[b]]`` and clear
    the flushed pending count so a subsequent non-spec/prefill step or replay
    never double-applies the same records."""
    spec_idx = tl.program_id(0)
    source_state_idx = tl.load(state_indices_ptr + spec_idx * stride_state_indices)
    record_row = tl.load(record_rows_ptr + spec_idx)
    commit_len = 0
    if record_row >= 0:
        commit_len = tl.load(pending_ptr + record_row)
    commit_len = tl.minimum(tl.maximum(commit_len, 0), SPEC_QUERY_LEN)
    valid = (source_state_idx > null_block_id) & (commit_len > 0)
    if (record_row >= 0) & (source_state_idx > null_block_id):
        tl.store(pending_ptr + record_row, 0)
    tl.store(commit_lens_ptr + spec_idx, tl.where(valid, commit_len, 0))
    tl.store(final_state_indices_ptr + spec_idx, source_state_idx)
    tl.store(boundary_state_indices_ptr + spec_idx, null_block_id)
    tl.store(boundary_recovery_lens_ptr + spec_idx, 0)


@triton.jit
def _defer_commit_boundary_only_kernel(
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    record_rows_ptr,
    pending_ptr,
    eager_ptr,
    null_block_id,
    stride_state_indices,
):
    """Deferred RecoverSSM after an align commit plan: commit row ``b`` eagerly
    only when ``eager[b] != 0`` AND the row actually crossed a mamba block
    boundary (``boundary_state_indices[b] > null_block_id``) OR migrated its
    final state slot away from ``state_indices[b]``
    (``final_state_indices[b] != source_state_idx``). Every other row defers its
    ``commit_len`` into ``pending[record_row]`` and zeroes ``commit_lens[b]``."""
    spec_idx = tl.program_id(0)
    record_row = tl.load(record_rows_ptr + spec_idx)
    source_state_idx = tl.load(state_indices_ptr + spec_idx * stride_state_indices).to(
        tl.int64
    )
    if (record_row < 0) | (source_state_idx <= null_block_id):
        return
    commit_len = tl.load(commit_lens_ptr + spec_idx)
    eager = tl.load(eager_ptr + spec_idx) != 0
    needs_commit = False
    if eager:
        final_state_idx = tl.load(final_state_indices_ptr + spec_idx).to(tl.int64)
        boundary_state_idx = tl.load(boundary_state_indices_ptr + spec_idx).to(tl.int64)
        needs_commit = (commit_len > 0) & (
            (boundary_state_idx > null_block_id) | (final_state_idx != source_state_idx)
        )
    if needs_commit:
        tl.store(pending_ptr + record_row, 0)
    else:
        tl.store(pending_ptr + record_row, commit_len)
        tl.store(commit_lens_ptr + spec_idx, 0)


def compute_eager_boundary_mask(
    seq_lens_cpu_upper_bound: torch.Tensor | None,
    query_lens_cpu: torch.Tensor,
    spec_rows: torch.Tensor,
    block_size: int,
    num_spec: int,
    *,
    max_in_flight_steps: int = 1,
    adaptive_verification: bool = False,
) -> torch.Tensor:
    """Return a CPU bool mask of speculative rows whose step window may cross a
    mamba block boundary (or migrate between block slots) and must therefore
    enter the boundary-aware commit path after sampling.

    ``seq_lens_cpu_upper_bound`` is ``c_cpu + q_upper`` (optimistic pre-step
    computed count plus pre-compaction scheduled tokens). With at most
    ``max_in_flight_steps`` unsettled prior steps (each rejecting at most
    ``num_spec`` drafts), the true GPU pre-step ``c_gpu`` and post-step
    ``c_gpu + q_gpu`` satisfy::

        max(0, end - q_bound - max_in_flight_steps * num_spec)
            <= c_gpu < c_gpu + q_gpu <= max(0, end)

    so a block boundary ``m * block_size`` (``m >= 1``) can lie in
    ``(c_gpu, c_gpu + q_gpu]`` only when ``low // block_size != high // block_size``.
    """
    num_spec_decodes = int(spec_rows.numel())
    if seq_lens_cpu_upper_bound is None:
        return torch.ones(num_spec_decodes, dtype=torch.bool)
    if num_spec_decodes == 0:
        return torch.zeros(0, dtype=torch.bool)
    end = seq_lens_cpu_upper_bound[spec_rows].to(torch.int64)
    q_bound = query_lens_cpu[spec_rows].to(torch.int64)
    if adaptive_verification:
        q_bound = q_bound.clamp(min=num_spec + 1)
    lag = max(max_in_flight_steps, 0) * max(num_spec, 0)
    low = (end - q_bound - lag).clamp(min=0)
    high = end.clamp(min=0)
    return (low // block_size) != (high // block_size)


def compute_pre_step_precopy_mask(
    num_computed_tokens_np: np.ndarray,
    block_size: int,
    num_spec: int,
    *,
    max_in_flight_steps: int = 1,
) -> np.ndarray:
    """Return a CPU bool mask of RecoverSSM spec rows whose true GPU
    ``num_computed`` may equal a positive multiple of ``block_size``, where
    pre-step slot ``c_gpu // block_size`` advances past ``(c_gpu - 1) // block_size``
    and requires copying the committed boundary block into the new running slot."""
    if num_computed_tokens_np.size == 0:
        return np.zeros(0, dtype=np.bool_)
    c_cpu = num_computed_tokens_np.astype(np.int64, copy=False)
    lag = max(max_in_flight_steps, 0) * max(num_spec, 0)
    low_minus_one = np.maximum(c_cpu - lag - 1, 0)
    return (low_minus_one // block_size) != (c_cpu // block_size)


@dataclass(slots=True)
class ROCmKDARecoverSSMDeferred:
    """Per-step deferred RecoverSSM state attached to ROCm KDA metadata."""

    record_rows: torch.Tensor
    pending: torch.Tensor
    eager: torch.Tensor | None
    context: "ROCmKDADeferredCommitContext" = field(repr=False, compare=False)
    state_indices: torch.Tensor = field(repr=False, compare=False)
    eager_rows: torch.Tensor | None = None
    flushed: bool = False

    def flush(self) -> None:
        """Fold pending replays into checkpoints once across all KDA layers."""
        if self.flushed:
            return
        self.flushed = True
        rows = self.state_indices.shape[0]
        if rows == 0:
            return
        self.context.flush(self.state_indices, self.record_rows[:rows], self.pending)


class ROCmDeferredStepCommit:
    """Per-step commit adapter passing deferred operands into the context."""

    def __init__(
        self,
        context: "ROCmKDADeferredCommitContext",
        deferred: ROCmKDARecoverSSMDeferred,
    ) -> None:
        self.context = context
        self.deferred = deferred

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
    ) -> None:
        self.context.commit(
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            request_indices=request_indices,
            block_table=block_table,
            num_computed_tokens=num_computed_tokens,
            mamba_block_size=mamba_block_size,
            record_rows=self.deferred.record_rows,
            pending=self.deferred.pending,
            eager=self.deferred.eager,
            eager_rows=self.deferred.eager_rows,
        )


@dataclass
class ROCmKDADeferredCommitContext(KDARecoverSSMCommitContext):
    """Pure-Triton deferred RecoverSSM commit/flush context for ROCm KDA."""

    @classmethod
    def create(  # type: ignore[override]
        cls,
        layers: Sequence[Any],
        *,
        spec_query_len: int,
        max_num_reqs: int,
    ) -> "ROCmKDADeferredCommitContext":
        context = super().create(
            layers,
            spec_query_len=spec_query_len,
            max_num_reqs=max_num_reqs,
            backend="triton",
        )
        assert isinstance(context, cls)
        return context

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
        record_rows: torch.Tensor | None = None,
        pending: torch.Tensor | None = None,
        eager: torch.Tensor | None = None,
        eager_rows: torch.Tensor | None = None,
    ) -> None:
        if pending is None:
            super().commit(
                num_accepted_tokens,
                state_indices,
                query_start_loc,
                request_indices=request_indices,
                block_table=block_table,
                num_computed_tokens=num_computed_tokens,
                mamba_block_size=mamba_block_size,
            )
            return
        batch = state_indices.shape[0]
        if batch == 0:
            return
        if batch > self.commit_lens.shape[0]:
            raise ValueError("KDA RecoverSSM commit batch exceeds its plan capacity")
        if query_start_loc.shape[0] != batch + 1:
            raise ValueError("KDA RecoverSSM commit metadata is incompatible")
        if request_indices is not None and request_indices.shape[0] < batch:
            raise ValueError("KDA RecoverSSM request mapping is too short")
        align_args = (block_table, num_computed_tokens, mamba_block_size)
        if any(arg is not None for arg in align_args) and any(
            arg is None for arg in align_args
        ):
            raise ValueError("KDA RecoverSSM align metadata is incomplete")
        if mamba_block_size is not None and mamba_block_size < self.spec_query_len:
            raise ValueError(
                "KDA RecoverSSM align block size must cover one speculative window"
            )
        if block_table is not None and block_table.ndim != 2:
            raise ValueError("KDA RecoverSSM block table must be two-dimensional")
        assert record_rows is not None

        block_table_stride = (0, 0) if block_table is None else block_table.stride()
        num_computed_stride = (
            0 if num_computed_tokens is None else num_computed_tokens.stride(0)
        )

        _prepare_commit_plan_kernel[(batch,)](
            num_accepted_tokens,
            request_indices,
            state_indices,
            query_start_loc,
            block_table,
            num_computed_tokens,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            mamba_block_size or 1,
            block_table.shape[1] if block_table is not None else 1,
            num_accepted_tokens.stride(0),
            request_indices.stride(0) if request_indices is not None else 0,
            state_indices.stride(0),
            query_start_loc.stride(0),
            block_table_stride[0],
            block_table_stride[1],
            num_computed_stride,
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=1,
        )
        if block_table is not None and eager is not None:
            _defer_commit_boundary_only_kernel[(batch,)](
                state_indices,
                self.commit_lens,
                self.final_state_indices,
                self.boundary_state_indices,
                record_rows,
                pending,
                eager,
                NULL_BLOCK_ID,
                state_indices.stride(0),
                num_warps=1,
            )
        else:
            _defer_commit_kernel[(batch,)](
                state_indices,
                self.commit_lens,
                record_rows,
                pending,
                eager,
                NULL_BLOCK_ID,
                state_indices.stride(0),
                num_warps=1,
            )
        if eager is None:
            return
        self._fold(
            state_indices,
            batch,
            block_table is not None,
            record_rows,
            active_rows=eager_rows,
        )

    def flush(
        self,
        state_indices: torch.Tensor,
        record_rows: torch.Tensor,
        pending: torch.Tensor,
    ) -> None:
        batch = state_indices.shape[0]
        if batch == 0:
            return
        if batch > self.commit_lens.shape[0]:
            raise ValueError("KDA RecoverSSM flush batch exceeds its plan capacity")
        _prepare_rocm_flush_plan_kernel[(batch,)](
            state_indices,
            record_rows,
            pending,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            state_indices.stride(0),
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=1,
        )
        self._fold(state_indices, batch, False, record_rows)

    def _fold(
        self,
        state_indices: torch.Tensor,
        batch: int,
        align: bool,
        record_rows: torch.Tensor | None = None,
        active_rows: torch.Tensor | None = None,
    ) -> None:
        grid_batch = batch if active_rows is None else int(active_rows.shape[0])
        if grid_batch == 0:
            return
        num_layers = len(self.checkpoints)
        conv_ref = self.conv_states[0]
        conv_dim = conv_ref.shape[1]
        block_history = triton.next_power_of_2(self.conv_history_len)
        conv_grid = (triton.cdiv(conv_dim, 256), grid_batch, num_layers)
        _compact_conv_state_kernel[conv_grid](
            conv_ref,
            self.conv_state_base_addrs,
            self.conv_state_block_strides,
            self.conv_state_dim_strides,
            self.conv_state_token_strides,
            state_indices,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            conv_dim,
            self.conv_history_len,
            state_indices.stride(0),
            BLOCK_D=256,
            BLOCK_HISTORY=block_history,
            ALIGN_MODE=align,
            HAS_ACTIVE_ROWS=active_rows is not None,
            active_rows_ptr=active_rows,
            num_warps=4,
        )
        state_ref = self.checkpoints[0]
        _, num_heads, value_dim, key_dim = state_ref.shape
        block_k = triton.next_power_of_2(key_dim)
        block_v = min(triton.next_power_of_2(value_dim), 32)
        grid = (
            triton.cdiv(value_dim, block_v),
            grid_batch,
            num_layers * num_heads,
        )
        _commit_kda_state_kernel[grid](
            state_ref,
            self.state_base_addrs,
            self.state_block_strides,
            self.correction_caches[0],
            self.correction_cache_base_addrs,
            self.correction_cache_block_strides,
            self.kg_caches[0],
            self.kg_cache_base_addrs,
            self.kg_cache_block_strides,
            self.A_log,
            self.dt_bias,
            state_indices,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            self.lower_bound or 0.0,
            NULL_BLOCK_ID,
            state_ref.stride(1),
            state_ref.stride(2),
            state_ref.stride(3),
            self.correction_caches[0].stride(1),
            self.correction_caches[0].stride(2),
            self.correction_caches[0].stride(3),
            self.kg_caches[0].stride(1),
            self.kg_caches[0].stride(2),
            self.kg_caches[0].stride(3),
            self.A_log.stride(0),
            self.A_log.stride(1),
            self.dt_bias.stride(0),
            self.dt_bias.stride(1),
            self.dt_bias.stride(2),
            state_indices.stride(0),
            record_rows,
            K=key_dim,
            V=value_dim,
            BK=block_k,
            BV=block_v,
            NUM_HEADS=num_heads,
            USE_LOWER_BOUND=self.lower_bound is not None,
            ALIGN_MODE=align,
            HAS_RECORD_ROWS=record_rows is not None,
            HAS_ACTIVE_ROWS=active_rows is not None,
            active_rows_ptr=active_rows,
            num_warps=4,
            num_stages=2,
        )


class ROCmDeferredRecoverSSMState(RecoverSSMState):
    """Per-request pending replay counts for ROCm deferred KDA RecoverSSM."""

    def __init__(self, max_num_reqs: int, device: torch.device) -> None:
        super().__init__()
        self.pending = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)

    def add_request(self, req_index: int) -> None:
        self.pending[req_index].fill_(0)

    def bind(
        self,
        attn_groups: list[list[AttentionGroup]],
        idx_mapping: torch.Tensor | None,
    ) -> None:
        """Bind pending counts and the step's request slots (None during capture)
        to ROCm RecoverSSM KDA metadata builders."""
        from vllm.models.kimi_k3.amd.kda_metadata import KimiK3ROCmKDAMetadataBuilder

        for group_list in attn_groups:
            for group in groups_with_metadata_builders(group_list):
                builder = group.get_metadata_builder(0)
                if not isinstance(builder, KimiK3ROCmKDAMetadataBuilder):
                    continue
                if not builder.use_recoverssm:
                    continue
                builder.recoverssm_pending = self.pending
                builder.recoverssm_request_slots = idx_mapping


def model_uses_deferred_recoverssm(model: Any) -> bool:
    """Return True when the model owns at least one KDA layer configured for
    fused deferred RecoverSSM."""
    modules_fn = getattr(model, "modules", None)
    if modules_fn is None:
        return False
    return any(
        bool(getattr(module, "use_deferred_recoverssm", False))
        for module in modules_fn()
    )
