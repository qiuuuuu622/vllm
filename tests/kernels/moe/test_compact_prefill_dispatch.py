# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L0 correctness, memory math, and wiring tests for Issue #24
(`VLLM_D28_COMPACT_PREFILL_DISPATCH=1`)."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest import mock

import pytest
import torch
import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
    plan_adaptive_rdma_chunks,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)


class _SimDispatchHandle(tuple):
    """5-tuple compatible DispatchHandle carrying optional compact metadata."""

    expert_offsets: torch.Tensor | None
    compact_rows: int | None
    _sim_meta: dict[str, Any]

    def __new__(
        cls,
        values,
        *,
        expert_offsets: torch.Tensor | None = None,
        compact_rows: int | None = None,
        sim_meta: dict[str, Any],
    ):
        obj = super().__new__(cls, values)
        obj.expert_offsets = expert_offsets
        obj.compact_rows = compact_rows
        obj._sim_meta = sim_meta
        return obj


class _SimDispatchResult(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor
    counts: torch.Tensor
    handle: _SimDispatchHandle
    recv_hook: Any


class _SimCombineResult(NamedTuple):
    data: torch.Tensor
    recv_hook: Any


@dataclass(frozen=True)
class _FakeDispatchLayout:
    data_bytes: int
    scale_bytes: int = 0


def _sim_ep_dispatch_and_combine(
    *,
    rank_xs: list[torch.Tensor],
    rank_scales: list[torch.Tensor],
    rank_topk_ids: list[torch.Tensor],
    rank_topk_weights: list[torch.Tensor],
    expert_scales: torch.Tensor,
    num_experts: int,
    capacity: int,
    compact: bool,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Faithful multi-rank reference simulator matching FlashInfer's exact CUDA
    dispatch/prefix-sum/planned-combine semantics for both padded 3D and compact
    2D layouts."""
    world_size = len(rank_xs)
    local_experts = num_experts // world_size
    hidden = rank_xs[0].shape[1]
    scale_cols = rank_scales[0].shape[1]
    top_k = rank_topk_ids[0].shape[1]
    cap = world_size * capacity
    compact_cap = min(local_experts * cap, cap * top_k)

    # 1. Per-destination-rank dispatch (exact rank-packet fanout + prefix sum).
    recv_records: list[dict[str, Any]] = []
    for dst_rank in range(world_size):
        counts = torch.zeros((local_experts,), dtype=torch.int32)
        ranges = torch.zeros((local_experts, world_size), dtype=torch.int64)
        per_src_rows: list[list[tuple[int, int, int, float]]] = [
            [] for _ in range(local_experts)
        ]
        # Accumulate counts & ranges per (source, local_expert).
        for src_rank in range(world_size):
            ids_s = rank_topk_ids[src_rank]
            wts_s = rank_topk_weights[src_rank]
            t_s = ids_s.shape[0]
            assert t_s <= capacity
            src_counts = torch.zeros((local_experts,), dtype=torch.int32)
            for tok in range(t_s):
                for k in range(top_k):
                    e = int(ids_s[tok, k].item())
                    if e < 0:
                        continue
                    if e // local_experts == dst_rank:
                        le = e % local_experts
                        src_counts[le] += 1
            for le in range(local_experts):
                c = int(src_counts[le].item())
                begin = int(counts[le].item())
                counts[le] = begin + c
                ranges[le, src_rank] = (begin << 32) | (c & 0xFFFFFFFF)
                # Track exact assignments in ascending (src_rank, tok, k) order.
            for tok in range(t_s):
                for k in range(top_k):
                    e = int(ids_s[tok, k].item())
                    if e < 0:
                        continue
                    if e // local_experts == dst_rank:
                        le = e % local_experts
                        per_src_rows[le].append(
                            (src_rank, tok, k, float(wts_s[tok, k].item()))
                        )

        # Exclusive prefix sum matching gin_compute_compact_expert_offsets.
        offsets = torch.zeros((local_experts + 1,), dtype=torch.int32)
        total = 0
        for le in range(local_experts):
            offsets[le] = total
            total += int(counts[le].item())
        offsets[local_experts] = total

        if compact:
            assert total <= compact_cap, (
                f"Compact overflow: total={total} > compact_cap={compact_cap}"
            )
            recv_x = torch.empty((compact_cap, hidden), dtype=rank_xs[0].dtype)
            recv_s = torch.empty((compact_cap, scale_cols), dtype=rank_scales[0].dtype)
            src_info = torch.full((compact_cap,), -1, dtype=torch.int32)
        else:
            recv_x = torch.empty(
                (local_experts, cap, hidden), dtype=rank_xs[0].dtype
            )
            recv_s = torch.empty(
                (local_experts, cap, scale_cols), dtype=rank_scales[0].dtype
            )
            src_info = torch.full((local_experts, cap), -1, dtype=torch.int32)

        # planned_rows[src, tok, k] -> flat row index (identical in CUDA!).
        planned_rows = torch.full((world_size, capacity, top_k), -1, dtype=torch.int64)
        planned_wts = torch.zeros((world_size, capacity, top_k), dtype=torch.float32)

        for le in range(local_experts):
            for slot, (src_rank, tok, k, wt) in enumerate(per_src_rows[le]):
                if compact:
                    row = int(offsets[le].item()) + slot
                    assert row < compact_cap
                    recv_x[row] = rank_xs[src_rank][tok]
                    recv_s[row] = rank_scales[src_rank][tok]
                    src_info[row] = tok
                else:
                    row = le * cap + slot
                    recv_x[le, slot] = rank_xs[src_rank][tok]
                    recv_s[le, slot] = rank_scales[src_rank][tok]
                    src_info[le, slot] = tok
                planned_rows[src_rank, tok, k] = row
                planned_wts[src_rank, tok, k] = wt

        # 2. Local expert compute (GROUPED_CONTIGUOUS for compact vs GROUPED_MASKED).
        if compact:
            expert_out = torch.zeros((compact_cap, hidden), dtype=torch.bfloat16)
            for le in range(local_experts):
                lo = int(offsets[le].item())
                hi = int(offsets[le + 1].item())
                if hi > lo:
                    ge = dst_rank * local_experts + le
                    # Deterministic nonlinear expert transform using data + scales.
                    scale_factor = (
                        recv_s[lo:hi, :1].to(torch.float32) * 0.01 + 1.0
                    )
                    expert_out[lo:hi] = (
                        recv_x[lo:hi].to(torch.float32)
                        * expert_scales[ge]
                        * scale_factor
                    ).to(torch.bfloat16)
        else:
            expert_out = torch.zeros(
                (local_experts, cap, hidden), dtype=torch.bfloat16
            )
            for le in range(local_experts):
                c = int(counts[le].item())
                if c > 0:
                    ge = dst_rank * local_experts + le
                    scale_factor = (
                        recv_s[le, :c, :1].to(torch.float32) * 0.01 + 1.0
                    )
                    expert_out[le, :c] = (
                        recv_x[le, :c].to(torch.float32)
                        * expert_scales[ge]
                        * scale_factor
                    ).to(torch.bfloat16)

        recv_records.append(
            dict(
                counts=counts,
                offsets=offsets,
                ranges=ranges,
                src_info=src_info,
                expert_out_flat=expert_out.view(-1, hidden),
                planned_rows=planned_rows,
                planned_wts=planned_wts,
            )
        )

    # 3. Planned combine using flat row indexing (identical across compact & padded).
    rank_outputs: list[torch.Tensor] = []
    for src_rank in range(world_size):
        t_s = rank_xs[src_rank].shape[0]
        out = torch.zeros((t_s, hidden), dtype=torch.bfloat16)
        ids_s = rank_topk_ids[src_rank]
        for tok in range(t_s):
            acc = torch.zeros((hidden,), dtype=torch.float32)
            # Match owner-order accumulation using planned_rows.
            seen_owners: list[int] = []
            for k in range(top_k):
                e = int(ids_s[tok, k].item())
                if e < 0:
                    continue
                owner = e // local_experts
                if owner not in seen_owners:
                    seen_owners.append(owner)
            for owner in seen_owners:
                rec = recv_records[owner]
                owner_partial = torch.zeros((hidden,), dtype=torch.float32)
                for k in range(top_k):
                    row = int(rec["planned_rows"][src_rank, tok, k].item())
                    if row >= 0:
                        wt = float(rec["planned_wts"][src_rank, tok, k].item())
                        leaf = rec["expert_out_flat"][row].to(torch.float32)
                        owner_partial += leaf * wt
                acc += owner_partial.to(torch.bfloat16).to(torch.float32)
            out[tok] = acc.to(torch.bfloat16)
        rank_outputs.append(out)
    return rank_outputs, recv_records


class _SimCompactRdmaBuffer:
    """Single-rank CPU simulator supporting BOTH legacy padded 3D and compact 2D
    `dispatch(..., compact=...)` + `combine(...)`, with optional deferred combine
    to catch any cross-slot buffer/offset aliasing."""

    def __init__(
        self,
        *,
        capacity: int,
        hidden: int,
        num_experts: int,
        num_ranks: int = 1,
        dispatch_dtype: str = "raw",
        communication_dtype: str = "nvfp4",
        combine_reduction: str = "nvfp4_local_partial_planned",
        dispatch_layout: Any = None,
        defer_combine: bool = False,
    ):
        self.num_ranks = num_ranks
        self.num_max_dispatch_tokens_per_rank = capacity
        self.hidden = hidden
        self.num_experts = num_experts
        self.dispatch_dtype = dispatch_dtype
        self.communication_dtype = communication_dtype
        self.combine_reduction = combine_reduction
        self.dispatch_layout = dispatch_layout
        self.device = torch.device("cpu")
        self._defer_combine = defer_combine
        self._pending_combine: Any = None
        self.dispatch_calls: list[dict[str, Any]] = []
        self.combine_calls: list[dict[str, Any]] = []

    def flush_pending_combine(self) -> None:
        if self._pending_combine is not None:
            fn = self._pending_combine
            self._pending_combine = None
            fn()

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        *,
        x_scales: torch.Tensor | None = None,
        input_dtype: str = "bf16",
        output_dtype: str = "wire",
        nvfp4_global_scale: float = 256.0,
        topk_weights: torch.Tensor | None = None,
        out: tuple[torch.Tensor, ...] | None = None,
        return_recv_hook: bool = False,
        compact: bool = False,
        expert_offsets: torch.Tensor | None = None,
    ) -> _SimDispatchResult:
        self.flush_pending_combine()
        assert x.is_contiguous() and topk_idx.dtype == torch.int32
        num_tokens, top_k = topk_idx.shape
        assert num_tokens <= self.num_max_dispatch_tokens_per_rank
        local_experts = self.num_experts // self.num_ranks
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        compact_cap = min(local_experts * cap, cap * top_k)

        if compact:
            if out is not None:
                assert len(out) == 6
                data, scales, counts, src_info, ranges, offsets = out
                assert data.shape == (compact_cap, *x.shape[1:])
                assert src_info.shape == (compact_cap,)
                assert offsets.shape == (local_experts + 1,)
            else:
                data = torch.empty((compact_cap, *x.shape[1:]), dtype=x.dtype)
                scales = (
                    torch.empty(
                        (compact_cap, *x_scales.shape[1:]), dtype=x_scales.dtype
                    )
                    if x_scales is not None
                    else torch.empty((compact_cap, 0), dtype=torch.uint8)
                )
                counts = torch.empty((local_experts,), dtype=torch.int32)
                src_info = torch.empty((compact_cap,), dtype=torch.int32)
                ranges = torch.empty(
                    (local_experts, self.num_ranks), dtype=torch.int64
                )
                offsets = (
                    expert_offsets
                    if expert_offsets is not None
                    else torch.empty((local_experts + 1,), dtype=torch.int32)
                )
        else:
            if out is not None:
                assert len(out) == 5
                data, scales, counts, src_info, ranges = out
                assert data.shape == (local_experts, cap, *x.shape[1:])
            else:
                data = torch.empty(
                    (local_experts, cap, *x.shape[1:]), dtype=x.dtype
                )
                scales = (
                    torch.empty(
                        (local_experts, cap, *x_scales.shape[1:]),
                        dtype=x_scales.dtype,
                    )
                    if x_scales is not None
                    else torch.empty((local_experts, cap, 0), dtype=torch.uint8)
                )
                counts = torch.empty((local_experts,), dtype=torch.int32)
                src_info = torch.empty((local_experts, cap), dtype=torch.int32)
                ranges = torch.empty(
                    (local_experts, self.num_ranks), dtype=torch.int64
                )
            offsets = None

        counts.zero_()
        ranges.zero_()
        per_e: list[list[tuple[int, int]]] = [[] for _ in range(local_experts)]
        for tok in range(num_tokens):
            for k in range(top_k):
                e = int(topk_idx[tok, k].item())
                if 0 <= e < local_experts:
                    per_e[e].append((tok, k))
        for e in range(local_experts):
            counts[e] = len(per_e[e])
            ranges[e, 0] = len(per_e[e])

        if compact:
            assert offsets is not None
            total = 0
            for e in range(local_experts):
                offsets[e] = total
                total += len(per_e[e])
            offsets[local_experts] = total
            assert total <= compact_cap
            # Poison unused tail to prove consumers never read past offsets[-1].
            data.zero_()
            scales.zero_()
            src_info.fill_(-1)
        else:
            data.zero_()
            scales.zero_()
            src_info.fill_(-1)

        planned_rows = torch.full((num_tokens, top_k), -1, dtype=torch.int64)
        for e in range(local_experts):
            for slot, (tok, k) in enumerate(per_e[e]):
                if compact:
                    assert offsets is not None
                    row = int(offsets[e].item()) + slot
                    data[row] = x[tok]
                    if x_scales is not None:
                        scales[row] = x_scales[tok]
                    src_info[row] = tok
                else:
                    row = e * cap + slot
                    data[e, slot] = x[tok]
                    if x_scales is not None:
                        scales[e, slot] = x_scales[tok]
                    src_info[e, slot] = tok
                planned_rows[tok, k] = row

        self.dispatch_calls.append(
            dict(
                num_tokens=num_tokens,
                compact=compact,
                out_len=None if out is None else len(out),
                data_ptr=data.data_ptr(),
                data_shape=tuple(data.shape),
            )
        )
        handle = _SimDispatchHandle(
            (
                src_info,
                ranges,
                self.num_max_dispatch_tokens_per_rank,
                self.hidden,
                self.num_experts,
            ),
            expert_offsets=offsets,
            compact_rows=compact_cap if compact else None,
            sim_meta=dict(
                planned_rows=planned_rows,
                topk_weights=(
                    None if topk_weights is None else topk_weights.clone()
                ),
                topk_idx=topk_idx.clone(),
                compact=compact,
                compact_cap=compact_cap,
            ),
        )
        return _SimDispatchResult(data, scales, counts, handle, None)

    def combine(
        self,
        x: torch.Tensor,
        handle: _SimDispatchHandle,
        *,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        global_scale: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        return_recv_hook: bool = False,
        accumulate: bool = False,
    ) -> _SimCombineResult:
        meta = handle._sim_meta
        compact = meta["compact"]
        if compact:
            assert handle.expert_offsets is not None
            assert x.shape == (meta["compact_cap"], self.hidden)
        else:
            local_experts = self.num_experts // self.num_ranks
            cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
            assert x.shape == (local_experts, cap, self.hidden)

        planned_rows = meta["planned_rows"]
        wts = (
            meta["topk_weights"]
            if meta["topk_weights"] is not None
            else topk_weights
        )
        assert wts is not None
        num_tokens, top_k = planned_rows.shape
        dest = (
            torch.empty((num_tokens, self.hidden), dtype=torch.bfloat16)
            if out is None
            else out
        )
        self.combine_calls.append(
            dict(
                num_tokens=num_tokens,
                compact=compact,
                x_shape=tuple(x.shape),
                accumulate=accumulate,
            )
        )

        def _exec() -> None:
            flat_x = x.view(-1, self.hidden)
            for tok in range(num_tokens):
                acc = (
                    dest[tok].to(torch.float32)
                    if accumulate
                    else torch.zeros((self.hidden,), dtype=torch.float32)
                )
                for k in range(top_k):
                    row = int(planned_rows[tok, k].item())
                    if row >= 0:
                        acc += flat_x[row].to(torch.float32) * float(
                            wts[tok, k].item()
                        )
                dest[tok] = acc.to(torch.bfloat16)

        if self._defer_combine:
            self._pending_combine = _exec
        else:
            _exec()
        return _SimCombineResult(dest, None)


class _SimCompactAwareExperts(mk.FusedMoEExpertsModular):
    """Minimal experts backend supporting both padded 3D (GROUPED_MASKED) and
    compact 2D (GROUPED_CONTIGUOUS) execution for bit-exact equivalence checks."""

    def __init__(
        self,
        *,
        local_experts: int,
        hidden_size: int,
        max_tokens_per_rank: int,
        num_dispatchers: int,
        expert_multipliers: torch.Tensor,
        on_before_apply: Any = None,
    ):
        self._local_experts = local_experts
        self._hidden_size = hidden_size
        self._max_tokens = max_tokens_per_rank
        self._num_dispatchers = num_dispatchers
        self._expert_multipliers = expert_multipliers
        self._on_before_apply = on_before_apply
        self._compact_max_rows: int | None = None
        self.quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        self.apply_calls: list[dict[str, Any]] = []

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    def enable_compact_grouped_contiguous(self, compact_max_rows: int) -> None:
        self._compact_max_rows = compact_max_rows

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        if self._compact_max_rows is not None:
            assert a1.dim() == 2
            return (
                self._local_experts,
                a1.size(0),
                self._hidden_size,
                self._hidden_size,
                topk_ids.size(1),
            )
        assert a1.dim() == 3
        return (
            self._local_experts,
            a1.size(1),
            self._hidden_size,
            self._hidden_size,
            topk_ids.size(1),
        )

    def workspace_dtype(self, in_dtype: torch.dtype) -> torch.dtype:
        return in_dtype

    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        if self._compact_max_rows is not None:
            r = self._compact_max_rows
            return ((r * K,), (r * K,), (r, K))
        cap = self._max_tokens * self._num_dispatchers
        return (
            (local_num_experts * cap * K,),
            (local_num_experts * cap * K,),
            (local_num_experts, cap, K),
        )

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        assert expert_tokens_meta is not None
        if self._on_before_apply is not None:
            self._on_before_apply(len(self.apply_calls))
        self.apply_calls.append(
            dict(
                input_shape=tuple(hidden_states.shape),
                output_shape=tuple(output.shape),
                has_offsets=expert_tokens_meta.expert_offsets is not None,
            )
        )
        if self._compact_max_rows is not None:
            offsets = expert_tokens_meta.expert_offsets
            assert offsets is not None
            assert hidden_states.dim() == 2 and output.dim() == 2
            for e in range(self._local_experts):
                lo = int(offsets[e].item())
                hi = int(offsets[e + 1].item())
                if hi > lo:
                    output[lo:hi] = (
                        hidden_states[lo:hi].to(torch.float32)
                        * self._expert_multipliers[e]
                    ).to(torch.bfloat16)
        else:
            counts = expert_tokens_meta.expert_num_tokens
            assert counts is not None
            assert hidden_states.dim() == 3 and output.dim() == 3
            for e in range(self._local_experts):
                c = int(counts[e].item())
                if c > 0:
                    output[e, :c] = (
                        hidden_states[e, :c].to(torch.float32)
                        * self._expert_multipliers[e]
                    ).to(torch.bfloat16)


def test_default_env_flag_is_off():
    assert envs.VLLM_D28_COMPACT_PREFILL_DISPATCH is False


def test_adaptive_chunk_plan_3way_ablation():
    # Track 1A EP4 Prefill max_num_batched_tokens=11151, target_chunks=3:
    # 1) 3-chunk compact mode (chunk_cap=3840) -> 3840 + 3840 + 3471
    n3, cap3 = plan_adaptive_rdma_chunks(
        11151, 3840, adaptive=True, target_chunks=3
    )
    assert (n3, cap3) == (3, 3840)
    sizes3 = [min((c + 1) * cap3, 11151) - min(c * cap3, 11151) for c in range(n3)]
    assert sizes3 == [3840, 3840, 3471]

    # 2) 4-chunk baseline / compact-4chunk mode (chunk_cap=2816) -> 2816*3 + 2703
    n4, cap4 = plan_adaptive_rdma_chunks(
        11151, 2816, adaptive=True, target_chunks=3
    )
    assert (n4, cap4) == (4, 2816)
    sizes4 = [min((c + 1) * cap4, 11151) - min(c * cap4, 11151) for c in range(n4)]
    assert sizes4 == [2816, 2816, 2816, 2703]


def test_compact_vram_math_ep4_prefill():
    # DSv4.1-Flash EP4: 400 physical experts (E_local=100), W=4, H=5120, I=2304.
    num_experts, world_size, hidden, inter = 400, 4, 5120, 2304
    local_experts = num_experts // world_size
    dispatch_row_bytes = hidden + (hidden // 32) + 4  # MXFP8 data + UE8M0 + src_info
    humming_eo_row_bytes = hidden * 2  # BF16 down_output (2 slots: common_0 + common_1)
    humming_ws2_row_bytes = inter + (inter // 32)  # MXFP8 quanted_down_input + scales

    for chunk, top_k in ((2816, 6), (3840, 6), (3840, 8)):
        legacy_rows = local_experts * world_size * chunk
        compact_rows = FlashInferRdmaPrepareAndFinalize.compact_output_rows(
            num_experts=num_experts,
            world_size=world_size,
            capacity=chunk,
            top_k=top_k,
        )
        assert compact_rows == world_size * chunk * top_k
        assert legacy_rows / compact_rows == pytest.approx(local_experts / top_k)

        legacy_disp_gib = legacy_rows * dispatch_row_bytes / (1024**3)
        compact_disp_gib = compact_rows * dispatch_row_bytes / (1024**3)
        legacy_ws_gib = (
            legacy_rows * (2 * humming_eo_row_bytes + humming_ws2_row_bytes)
            / (1024**3)
        )
        compact_ws_gib = (
            compact_rows * (2 * humming_eo_row_bytes + humming_ws2_row_bytes)
            / (1024**3)
        )
        # Verify 3840 top_k=6 exact memory budget matches engineering estimates.
        if chunk == 3840 and top_k == 6:
            assert legacy_disp_gib == pytest.approx(7.559, abs=0.01)
            assert compact_disp_gib == pytest.approx(0.454, abs=0.01)
            # 3-slot FULL_DUPLEX=1 dispatch + Humming workspaces fit in 3.33 GiB
            # vs 55.4 GiB!
            assert 3 * compact_disp_gib + compact_ws_gib < 3.4
            assert 3 * legacy_disp_gib + legacy_ws_gib > 55.0


@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize(
    "scenario",
    [
        "empty_experts_and_zero_token_rank",
        "single_expert_hotspot_100pct",
        "single_rank_full_saturation_worst_case",
        "non_multiple_tail_chunks",
    ],
)
def test_compact_vs_legacy_bit_exact_scenarios(top_k: int, scenario: str):
    """Verify bit-exact (zero-diff) equivalence across 4 EP ranks under empty
    experts, 100% single-expert hotspot, worst-case rank saturation, and
    non-multiple tail chunks."""
    torch.manual_seed(1234 + top_k)
    world_size = 4
    local_experts = 16
    num_experts = world_size * local_experts
    capacity = 20
    hidden = 64
    scale_cols = hidden // 32

    if scenario == "empty_experts_and_zero_token_rank":
        # Rank 1 sends 0 tokens; ranks 0/2/3 only hit experts {0, 3, 15, 31, 48}.
        token_counts = [11, 0, 7, 13]
        allowed = [0, 3, 15, 31, 48, 49, 50, 51]
    elif scenario == "single_expert_hotspot_100pct":
        # Every token on every rank routes pick 0 to expert 0 (and remaining picks
        # to distinct experts on rank 0 or -1): 100% of all W*C tokens hit expert 0!
        token_counts = [capacity] * world_size
        allowed = None
    elif scenario == "single_rank_full_saturation_worst_case":
        # Every rank sends full capacity tokens, ALL top_k distinct picks target
        # rank 2's local experts -> rank 2 receives exactly W*C*top_k rows!
        token_counts = [capacity] * world_size
        allowed = list(range(2 * local_experts, 3 * local_experts))
    else:
        # Non-multiple tail chunk lengths mirroring 3471 / 2703 modulo patterns.
        token_counts = [19, 17, 15, 13]
        allowed = list(range(num_experts))

    rank_xs, rank_scales, rank_ids, rank_wts = [], [], [], []
    for r in range(world_size):
        t = token_counts[r]
        rank_xs.append(torch.randn((t, hidden), dtype=torch.bfloat16))
        rank_scales.append(torch.randint(1, 32, (t, scale_cols), dtype=torch.uint8))
        ids = torch.full((t, top_k), -1, dtype=torch.int32)
        for tok in range(t):
            if scenario == "single_expert_hotspot_100pct":
                # Pick 0 is ALWAYS expert 0; remaining picks are distinct or -1.
                ids[tok, 0] = 0
                for k in range(1, top_k):
                    ids[tok, k] = k if (tok + r + k) % 2 == 0 else -1
            else:
                assert allowed is not None
                perm = torch.randperm(len(allowed))[:top_k]
                for k in range(top_k):
                    ids[tok, k] = allowed[int(perm[k].item())]
        wts = torch.softmax(torch.randn((t, top_k), dtype=torch.float32), dim=-1)
        rank_ids.append(ids)
        rank_wts.append(wts)

    expert_scales = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32)

    out_legacy, rec_legacy = _sim_ep_dispatch_and_combine(
        rank_xs=rank_xs,
        rank_scales=rank_scales,
        rank_topk_ids=rank_ids,
        rank_topk_weights=rank_wts,
        expert_scales=expert_scales,
        num_experts=num_experts,
        capacity=capacity,
        compact=False,
    )
    out_compact, rec_compact = _sim_ep_dispatch_and_combine(
        rank_xs=rank_xs,
        rank_scales=rank_scales,
        rank_topk_ids=rank_ids,
        rank_topk_weights=rank_wts,
        expert_scales=expert_scales,
        num_experts=num_experts,
        capacity=capacity,
        compact=True,
    )

    # Verify exact hotspot / saturation counts and bit-exact outputs.
    if scenario == "single_expert_hotspot_100pct":
        assert int(rec_compact[0]["counts"][0].item()) == world_size * capacity
    if scenario == "single_rank_full_saturation_worst_case":
        assert (
            int(rec_compact[2]["offsets"][-1].item())
            == world_size * capacity * top_k
        )
        assert int(rec_compact[0]["offsets"][-1].item()) == 0
    for r in range(world_size):
        assert torch.equal(rec_compact[r]["counts"], rec_legacy[r]["counts"])
        assert torch.equal(rec_compact[r]["ranges"], rec_legacy[r]["ranges"])
        assert torch.equal(out_compact[r], out_legacy[r])


@pytest.mark.parametrize("num_slots", [2, 3])
def test_compact_chunk_pipeline_2slot_and_3slot_reuse(num_slots: int):
    """Verify 2-slot (FULL_DUPLEX=0) and 3-slot (FULL_DUPLEX=1) continuous reuse
    with deferred combine, non-multiple tail chunks, and bit-exact equality vs
    both legacy padded chunk pipeline and independent serial ground truth."""
    torch.manual_seed(42 + num_slots)
    hidden = 4096
    num_experts = 16
    capacity = 16
    top_k = 6
    # 5 chunks wrapping all 2-slot & 3-slot buffers with non-multiple tail:
    # 16 + 16 + 16 + 16 + 11 = 75 tokens
    total_tokens = 75
    num_chunks = 5

    a1 = torch.randn((total_tokens, hidden), dtype=torch.bfloat16)
    topk_ids = torch.stack(
        [
            torch.randperm(num_experts, dtype=torch.int32)[:top_k]
            for _ in range(total_tokens)
        ]
    )
    topk_weights = torch.softmax(
        torch.randn((total_tokens, top_k), dtype=torch.float32), dim=-1
    )
    expert_mults = torch.linspace(0.6, 1.4, num_experts, dtype=torch.float32)
    dummy_w = torch.empty((num_experts, 1), dtype=torch.bfloat16)

    # Independent serial reference (zero pipelining / zero slot reuse).
    out_ref = torch.empty_like(a1)
    for tok in range(total_tokens):
        acc = torch.zeros((hidden,), dtype=torch.float32)
        for k in range(top_k):
            e = int(topk_ids[tok, k].item())
            leaf = (a1[tok].to(torch.float32) * expert_mults[e]).to(torch.bfloat16)
            acc += leaf.to(torch.float32) * float(topk_weights[tok, k].item())
        out_ref[tok] = acc.to(torch.bfloat16)

    def _run(
        compact: bool,
    ) -> tuple[
        torch.Tensor, list[_SimCompactRdmaBuffer], _SimCompactAwareExperts
    ]:
        bufs = tuple(
            _SimCompactRdmaBuffer(
                capacity=capacity,
                hidden=hidden,
                num_experts=num_experts,
                num_ranks=1,
                dispatch_dtype="bf16",
                communication_dtype="nvfp4",
                combine_reduction="nvfp4_local_partial_planned",
                defer_combine=True,
            )
            for _ in range(num_slots)
        )
        pf = FlashInferRdmaPrepareAndFinalize(
            buffers=bufs,
            max_tokens_per_rank=capacity,
            num_dispatchers=1,
            chunk_pipeline=True,
            compact_dispatch=compact,
            experts_per_token=top_k,
        )

        # Model GPU `moe_stream.wait_event(ev_c[c - 2])` before MoE(c) reuses
        # `expert_out_slots[c % 2]`, while keeping C(c - 1) deferred in flight.
        def _wait_ev_c_minus_2(chunk_idx: int) -> None:
            if chunk_idx >= 2:
                bufs[(chunk_idx - 2) % num_slots].flush_pending_combine()

        experts = _SimCompactAwareExperts(
            local_experts=num_experts,
            hidden_size=hidden,
            max_tokens_per_rank=capacity,
            num_dispatchers=1,
            expert_multipliers=expert_mults,
            on_before_apply=_wait_ev_c_minus_2,
        )
        pf.post_init_setup(experts)
        out = torch.empty_like(a1)
        res = pf.run_chunk_pipeline(
            output=out,
            a1=a1,
            w1=dummy_w,
            w2=dummy_w,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
            chunk_cap=capacity,
            num_chunks=num_chunks,
        )
        for b in bufs:
            b.flush_pending_combine()
        return res, list(bufs), experts

    out_legacy, legacy_bufs, legacy_experts = _run(compact=False)
    out_compact, compact_bufs, compact_experts = _run(compact=True)

    assert torch.equal(out_legacy, out_ref)
    assert torch.equal(out_compact, out_ref)
    assert torch.equal(out_compact, out_legacy)
    # Verify compact dispatch used persistent 6-tensor out= and compact 2D shapes.
    expected_rows = min(num_experts * capacity, capacity * top_k)
    for b in compact_bufs:
        if b.dispatch_calls:
            ptrs = {c["data_ptr"] for c in b.dispatch_calls}
            assert len(ptrs) == 1  # persistent buffer reused across chunks
            for c in b.dispatch_calls:
                assert c["compact"] is True
                assert c["out_len"] == 6
                assert c["data_shape"] == (expected_rows, hidden)
    assert all(c["has_offsets"] for c in compact_experts.apply_calls)
    assert all(
        c["input_shape"] == (expected_rows, hidden)
        for c in compact_experts.apply_calls
    )
    assert all(not c["has_offsets"] for c in legacy_experts.apply_calls)


def test_compact_monolithic_small_batch_consistency():
    """Small batches falling back to monolithic prepare()/finalize() must stay
    in compact 2D layout and match legacy padded bit-for-bit."""
    torch.manual_seed(99)
    hidden, num_experts, capacity, top_k = 4096, 16, 16, 6
    tokens = 7
    a1 = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    topk_ids = torch.stack(
        [torch.randperm(num_experts, dtype=torch.int32)[:top_k] for _ in range(tokens)]
    )
    topk_weights = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32), dim=-1
    )
    expert_mults = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32)

    def _run(compact: bool) -> torch.Tensor:
        bufs = tuple(
            _SimCompactRdmaBuffer(
                capacity=capacity,
                hidden=hidden,
                num_experts=num_experts,
                num_ranks=1,
                dispatch_dtype="bf16",
                communication_dtype="nvfp4",
                combine_reduction="nvfp4_local_partial_planned",
            )
            for _ in range(2)
        )
        pf = FlashInferRdmaPrepareAndFinalize(
            buffers=bufs,
            max_tokens_per_rank=capacity,
            num_dispatchers=1,
            chunk_pipeline=True,
            compact_dispatch=compact,
            experts_per_token=top_k,
        )
        experts = _SimCompactAwareExperts(
            local_experts=num_experts,
            hidden_size=hidden,
            max_tokens_per_rank=capacity,
            num_dispatchers=1,
            expert_multipliers=expert_mults,
        )
        pf.post_init_setup(experts)
        a1q, a1q_scale, meta, _, _ = pf.prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            None,
            False,
            FUSED_MOE_UNQUANTIZED_CONFIG,
            defer_input_quant=True,
        )
        assert meta is not None
        assert (meta.expert_offsets is not None) == compact
        _, M_full, N, K, tk = experts.moe_problem_size(a1q, None, None, topk_ids)
        ws13_s, ws2_s, out_s = experts.workspace_shapes(
            M_full, N, K, tk, num_experts, num_experts, meta, MoEActivation.SILU
        )
        eo = torch.empty(out_s, dtype=torch.bfloat16)
        experts.apply(
            eo,
            a1q,
            None,
            None,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            num_experts,
            None,
            a1q_scale,
            None,
            torch.empty(ws13_s, dtype=torch.bfloat16),
            torch.empty(ws2_s, dtype=torch.bfloat16),
            meta,
            False,
        )
        out = torch.empty_like(a1)
        pf.finalize(
            out,
            eo,
            topk_weights,
            topk_ids,
            False,
            TopKWeightAndReduceDelegate(),
        )
        return out

    assert torch.equal(_run(True), _run(False))


def test_post_init_setup_fallback_for_non_humming_experts():
    """If VLLM_D28_COMPACT_PREFILL_DISPATCH=1 is paired with an experts backend
    that does not implement enable_compact_grouped_contiguous, post_init_setup
    must cleanly fall back to padded 5-tensor dispatch buffers."""
    hidden, num_experts, capacity, top_k = 4096, 16, 16, 6
    bufs = tuple(
        _SimCompactRdmaBuffer(
            capacity=capacity,
            hidden=hidden,
            num_experts=num_experts,
            num_ranks=1,
            dispatch_dtype="bf16",
            communication_dtype="nvfp4",
            combine_reduction="nvfp4_local_partial_planned",
        )
        for _ in range(2)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=capacity,
        num_dispatchers=1,
        chunk_pipeline=True,
        compact_dispatch=True,
        experts_per_token=top_k,
    )
    assert pf._compact_dispatch is True
    # Dummy experts without enable_compact_grouped_contiguous
    dummy_experts = SimpleNamespace(
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
        expects_unquantized_inputs=True,
    )
    pf.post_init_setup(dummy_experts)  # type: ignore[arg-type]
    assert pf._compact_dispatch is False
    # Subsequent dispatch_out must be padded 5-tensor layout.
    padded_out = pf._get_wave_dispatch_out(
        bufs[0],
        local_experts=num_experts,
        hidden_size=hidden,
        output_dtype="wire",
        device=torch.device("cpu"),
    )
    assert padded_out is not None and len(padded_out) == 5
    assert padded_out[0].shape == (num_experts, capacity, hidden)


def test_batched_humming_compact_grouped_contiguous_wiring():
    """Verify BatchedHummingGroupedExperts switches to GROUPED_CONTIGUOUS,
    preserves skip_w13_input_quant_workspace, shrinks workspace_shapes to 2D
    compact rows, and forwards expert_offsets to humming_forward."""
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        BatchedHummingGroupedExperts,
    )

    inst = object.__new__(BatchedHummingGroupedExperts)
    inst.num_experts = 100
    inst.global_num_experts = 400
    inst.max_num_tokens = 3840
    inst.num_dispatchers = 4
    inst._ep_size = 4
    inst._gate_up_dim = 4608
    inst._intermediate_dim = 2304
    inst._hidden_dim = 5120
    inst._indexed_input = False
    inst._gate_up_input_width = 5120
    inst._down_input_width = 2304
    inst._a_torch_dtype = torch.float8_e4m3fn
    inst._c_torch_dtype = torch.bfloat16
    inst._down_a_torch_dtype = torch.float8_e4m3fn
    inst._w13_group_scale = (40, torch.int32)
    inst._w2_group_scale = (18, torch.int32)
    inst._w13_fused_silu_mxfp8 = True
    inst._w13_fused_can_bypass = False
    inst._w13_fused_auto_gate = False
    inst._w13_fused_activation = MoEActivation.SILU
    inst._w13_fused_compute_config_str = '{"gemm_type":"grouped_contiguous"}'
    inst.compute_config_str = '{"gemm_type":"grouped_contiguous"}'
    inst.w13_fused_tuning_config = []
    inst.w13_unfused_tuning_config = []
    inst.w2_tuning_config = []
    inst.w13_fused_tuning_config_str = "[]"
    inst.w13_unfused_tuning_config_str = "[]"
    inst.w2_tuning_config_str = "[]"
    inst._sliced_tuning_config_strs = {}
    inst.skip_w13_input_quant_workspace = True
    inst._compact_grouped_contiguous = False
    inst._compact_max_rows = None
    inst.moe_config = SimpleNamespace(in_dtype=torch.bfloat16, experts_per_token=6)
    inst.humming_configs = {
        "w13": SimpleNamespace(num_experts=100, shape_k=5120, pad_shape_k=0),
        "w2": SimpleNamespace(num_experts=100, shape_k=2304, pad_shape_k=0),
    }

    # Before compact mode: padded 3D shapes (100 * 15360 = 1,536,000 rows).
    ws1_pad, ws2_pad, out_pad = inst._workspace_shapes(3840, 6, MoEActivation.SILU)
    assert out_pad == (100, 15360, 5120)

    # Enable compact mode with 92,160 rows (mocking init_humming_moe so CPU test
    # does not require Humming CUDA library).
    with mock.patch.object(inst, "init_humming_moe") as mock_init:
        inst.enable_compact_grouped_contiguous(92160)
        mock_init.assert_called_once()
    assert inst._compact_grouped_contiguous is True
    assert inst._compact_max_rows == 92160
    assert inst.skip_w13_input_quant_workspace is True

    ws1_cmp, ws2_cmp, out_cmp = inst._workspace_shapes(3840, 6, MoEActivation.SILU)
    assert out_cmp == (92160, 5120)
    assert ws1_pad[0] / ws1_cmp[0] == pytest.approx(100 / 6, rel=1e-3)
    assert ws2_pad[0] / ws2_cmp[0] == pytest.approx(100 / 6, rel=1e-3)

    # Verify moe_problem_size accepts 2D compact input.
    a1_2d = torch.empty((92160, 5120), dtype=torch.float8_e4m3fn)
    w_dummy = torch.empty((100, 1), dtype=torch.uint8)
    ids = torch.zeros((3840, 6), dtype=torch.int32)
    assert inst.moe_problem_size(a1_2d, w_dummy, w_dummy, ids) == (
        100,
        92160,
        2304,
        5120,
        6,
    )

    # Verify _apply_experts, apply_w13_and_prepare_w2, apply_w2 pass expert_offsets.
    inst.num_experts = 4
    inst._compact_max_rows = 12
    inst.humming_configs = {
        "w13": SimpleNamespace(num_experts=4, shape_k=5120, pad_shape_k=0),
        "w2": SimpleNamespace(num_experts=4, shape_k=2304, pad_shape_k=0),
    }
    offsets = torch.tensor([0, 3, 3, 8, 12], dtype=torch.int32)
    counts = torch.tensor([3, 0, 5, 4], dtype=torch.int32)
    meta = mk.ExpertTokensMetadata(
        expert_num_tokens=counts, expert_num_tokens_cpu=None, expert_offsets=offsets
    )
    ws1_s, ws2_s, out_s = inst._workspace_shapes(2, 6, MoEActivation.SILU)
    ws1 = torch.empty(ws1_s, dtype=torch.bfloat16)
    ws2 = torch.empty(ws2_s, dtype=torch.bfloat16)
    out = torch.empty(out_s, dtype=torch.bfloat16)
    inp = torch.empty((12, 5120), dtype=torch.float8_e4m3fn)
    sc = torch.empty((12, 40), dtype=torch.int32)
    w1_s = torch.empty((4, 1), dtype=torch.uint8)
    w2_s = torch.empty((4, 1), dtype=torch.uint8)
    recorded_layouts: list[tuple[str, Any]] = []

    def _fake_forward(sublayer_name, **kwargs):
        recorded_layouts.append((sublayer_name, kwargs["expert_layout"]))
        return kwargs["outputs"]

    with (
        mock.patch.object(inst, "estimate_local_valid_shape_m", return_value=12),
        mock.patch.object(inst, "humming_forward", side_effect=_fake_forward),
        mock.patch.object(
            inst,
            "process_input",
            side_effect=lambda sub, **kw: (kw["inputs"], kw.get("input_scale"), None),
        ),
    ):
        inst._apply_experts(
            output=out,
            hidden_states=inp,
            w1=w1_s,
            w2=w2_s,
            topk_ids=torch.zeros((2, 6), dtype=torch.int32),
            activation=MoEActivation.SILU,
            a1q_scale=sc,
            workspace13=ws1,
            workspace2=ws2,
            expert_tokens_meta=meta,
            apply_router_weight_on_input=False,
        )
        w2_in, w2_sc, w2_sc2, vm, hdim = inst.apply_w13_and_prepare_w2(
            hidden_states=inp,
            w1=w1_s,
            topk_ids=torch.zeros((2, 6), dtype=torch.int32),
            activation=MoEActivation.SILU,
            a1q_scale=sc,
            workspace13=ws1,
            workspace2=ws2,
            expert_tokens_meta=meta,
            apply_router_weight_on_input=False,
        )
        inst.apply_w2(
            output=out,
            w2_inputs=w2_in,
            w2=w2_s,
            w2_input_scale=w2_sc,
            w2_input_scale_2=w2_sc2,
            valid_shape_m=vm,
            hidden_dim=hdim,
            expert_tokens_meta=meta,
        )

    assert len(recorded_layouts) == 4
    assert [name for name, _ in recorded_layouts] == ["w13", "w2", "w13", "w2"]
    assert all(layout is offsets for _, layout in recorded_layouts)
