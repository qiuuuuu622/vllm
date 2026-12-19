# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for opt-in `VLLM_HUMMING_COMPACT_ROW_CAP` on D28 compact
GROUPED_CONTIGUOUS Humming MoE workspaces and RDMA chunk-pipeline / modular
kernel dynamic overflow fallback."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest import mock

import pytest
import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import CUDAGraphMode
from vllm.forward_context import cudagraph_capture_warmup
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
    plan_adaptive_rdma_chunks,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)


def _make_batched_humming_stub(
    *,
    num_experts: int = 28,
    global_num_experts: int = 896,
    max_num_tokens: int = 1024,
    num_dispatchers: int = 32,
    hidden_dim: int = 3584,
    intermediate_dim: int = 3072,
    w13_fused_can_bypass: bool = False,
    skip_w13_input_quant_workspace: bool = True,
) -> BatchedHummingGroupedExperts:
    inst = object.__new__(BatchedHummingGroupedExperts)
    inst.num_experts = num_experts
    inst.global_num_experts = global_num_experts
    inst.max_num_tokens = max_num_tokens
    inst.num_dispatchers = num_dispatchers
    inst._ep_size = num_dispatchers
    inst._gate_up_dim = 2 * intermediate_dim
    inst._intermediate_dim = intermediate_dim
    inst._hidden_dim = hidden_dim
    inst._indexed_input = False
    inst._gate_up_input_width = hidden_dim
    inst._down_input_width = intermediate_dim
    inst._a_torch_dtype = torch.float8_e4m3fn
    inst._c_torch_dtype = torch.bfloat16
    inst._down_a_torch_dtype = torch.float8_e4m3fn
    inst._w13_group_scale = (hidden_dim // 128, torch.int32)
    inst._w2_group_scale = (intermediate_dim // 128, torch.int32)
    inst._w13_fused_silu_mxfp8 = True
    inst._w13_fused_can_bypass = w13_fused_can_bypass
    inst._w13_fused_auto_gate = w13_fused_can_bypass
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
    inst.skip_w13_input_quant_workspace = skip_w13_input_quant_workspace
    inst._compact_grouped_contiguous = False
    inst._compact_max_rows = None
    inst._compact_full_max_rows = None
    inst._active_compact_exec_rows = None
    inst._active_chunk_global_num_tokens = None
    inst.moe_config = SimpleNamespace(
        in_dtype=torch.bfloat16,
        experts_per_token=16,
    )
    inst.quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
    inst.humming_configs = {
        "w13": SimpleNamespace(
            num_experts=num_experts, shape_k=hidden_dim, pad_shape_k=0
        ),
        "w2": SimpleNamespace(
            num_experts=num_experts, shape_k=intermediate_dim, pad_shape_k=0
        ),
    }
    return inst


class _FlashInferStyleDispatchHandle(tuple):
    """Mimics `flashinfer.comm.rdma_moe_alltoall.DispatchHandle` constructor
    and attributes verbatim so handle-slicing checks exact compatibility."""

    _owner: object
    precision: str
    _combine_plan: Any
    expert_offsets: torch.Tensor | None
    compact_rows: int | None

    def __new__(
        cls,
        values,
        *,
        owner,
        precision,
        combine_plan=None,
        expert_offsets=None,
        compact_rows=None,
    ):
        obj = super().__new__(cls, values)
        obj._owner = owner
        obj.precision = precision
        obj._combine_plan = combine_plan
        obj.expert_offsets = expert_offsets
        obj.compact_rows = compact_rows
        return obj


class _SimDispatchResult(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor
    counts: torch.Tensor
    handle: _FlashInferStyleDispatchHandle
    recv_hook: Any


class _SimCombineResult(NamedTuple):
    data: torch.Tensor
    recv_hook: Any


class _SimStrictFlashInferCompactBuffer:
    """CPU RDMA buffer enforcing FlashInfer's exact C++/Python compact shape
    invariants:
    - `dispatch(compact=True)` requires `recv_x.size(0) >= full_compact_cap`.
    - `combine(x, handle)` enforces `x.shape == (handle.compact_rows, hidden)`
      and `handle[0].shape == (handle.compact_rows,)` and checks every accessed
      row `< handle.compact_rows` (matching `EP_DEVICE_ASSERT(row < max_rows)`).
    """

    def __init__(
        self,
        *,
        capacity: int,
        hidden: int,
        num_experts: int,
        num_ranks: int = 1,
        combine_reduction: str = "nvfp4_local_partial_planned",
    ):
        self.num_ranks = num_ranks
        self.num_max_dispatch_tokens_per_rank = capacity
        self.hidden = hidden
        self.num_experts = num_experts
        self.dispatch_dtype = "bf16"
        self.communication_dtype = "nvfp4"
        self.combine_reduction = combine_reduction
        self.dispatch_layout = None
        self.device = torch.device("cpu")
        self._owner = object()
        self.combine_calls: list[dict[str, Any]] = []
        self._plans: dict[int, dict[str, Any]] = {}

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
        assert compact is True
        num_tokens, top_k = topk_idx.shape
        local_experts = self.num_experts // self.num_ranks
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        full_compact_cap = min(local_experts * cap, cap * top_k)

        if out is not None:
            assert len(out) == 6
            data, scales, counts, src_info, ranges, offsets = out
            assert data.shape == (full_compact_cap, self.hidden)
            assert src_info.shape == (full_compact_cap,)
            assert offsets.shape == (local_experts + 1,)
        else:
            data = torch.empty((full_compact_cap, self.hidden), dtype=x.dtype)
            scales = torch.empty((full_compact_cap, 0), dtype=torch.uint8)
            counts = torch.empty((local_experts,), dtype=torch.int32)
            src_info = torch.empty((full_compact_cap,), dtype=torch.int32)
            ranges = torch.empty((local_experts, self.num_ranks), dtype=torch.int64)
            offsets = torch.empty((local_experts + 1,), dtype=torch.int32)

        counts.zero_()
        ranges.zero_()
        per_e: list[list[tuple[int, int]]] = [[] for _ in range(local_experts)]
        for tok in range(num_tokens):
            for k in range(top_k):
                e = int(topk_idx[tok, k].item())
                if 0 <= e < local_experts:
                    per_e[e].append((tok, k))
        total = 0
        for e in range(local_experts):
            counts[e] = len(per_e[e])
            ranges[e, 0] = len(per_e[e])
            offsets[e] = total
            total += len(per_e[e])
        offsets[local_experts] = total
        assert total <= full_compact_cap

        data.zero_()
        src_info.fill_(-1)
        planned_rows = torch.full((num_tokens, top_k), -1, dtype=torch.int64)
        for e in range(local_experts):
            base = int(offsets[e].item())
            for slot, (tok, k) in enumerate(per_e[e]):
                row = base + slot
                data[row] = x[tok]
                src_info[row] = tok
                planned_rows[tok, k] = row

        plan = SimpleNamespace(
            tensors=(),
            tokens=num_tokens,
            topk=top_k,
            owner=self._owner,
            planned_rows=planned_rows,
            topk_weights=None if topk_weights is None else topk_weights.clone(),
            actual_rows=total,
        )
        handle = _FlashInferStyleDispatchHandle(
            (
                src_info,
                ranges,
                self.num_max_dispatch_tokens_per_rank,
                self.hidden,
                self.num_experts,
            ),
            owner=self._owner,
            precision=self.communication_dtype,
            combine_plan=plan,
            expert_offsets=offsets,
            compact_rows=full_compact_cap,
        )
        return _SimDispatchResult(data, scales, counts, handle, None)

    def combine(
        self,
        x: torch.Tensor,
        handle: _FlashInferStyleDispatchHandle,
        *,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        global_scale: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        return_recv_hook: bool = False,
        accumulate: bool = False,
    ) -> _SimCombineResult:
        # Mirror FlashInfer `_combine_planned` + C++ `GinBuffer::combine` checks.
        assert isinstance(handle, _FlashInferStyleDispatchHandle)
        assert handle._owner is self._owner
        assert handle.precision == self.communication_dtype
        src_info, _, _, hidden, _ = handle
        assert hidden == self.hidden
        compact_rows = handle.compact_rows
        assert isinstance(compact_rows, int) and compact_rows > 0
        assert x.shape == (compact_rows, self.hidden), (
            f"x.shape={tuple(x.shape)} != ({compact_rows}, {self.hidden})"
        )
        assert src_info.shape == (compact_rows,), (
            f"src_info.shape={tuple(src_info.shape)} != ({compact_rows},)"
        )
        if global_scale is not None:
            assert global_scale.shape == (compact_rows, 1)

        plan = handle._combine_plan
        planned_rows = plan.planned_rows
        wts = plan.topk_weights if plan.topk_weights is not None else topk_weights
        assert wts is not None
        num_tokens, top_k = planned_rows.shape
        dest = (
            torch.empty((num_tokens, self.hidden), dtype=torch.bfloat16)
            if out is None
            else out
        )
        for tok in range(num_tokens):
            acc = (
                dest[tok].to(torch.float32)
                if accumulate
                else torch.zeros((self.hidden,), dtype=torch.float32)
            )
            for k in range(top_k):
                row = int(planned_rows[tok, k].item())
                if row >= 0:
                    # Mirrors `EP_DEVICE_ASSERT(size_t(row) < max_rows)`.
                    assert row < compact_rows, (
                        f"Combine row OOB: row={row} >= compact_rows={compact_rows}"
                    )
                    assert int(src_info[row].item()) == tok
                    acc += x[row].to(torch.float32) * float(wts[tok, k].item())
            dest[tok] = acc.to(torch.bfloat16)

        self.combine_calls.append(
            dict(
                x_rows=int(x.size(0)),
                src_info_rows=int(src_info.size(0)),
                handle_compact_rows=compact_rows,
                actual_rows=plan.actual_rows,
            )
        )
        return _SimCombineResult(dest, None)


def test_default_env_var_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert envs.VLLM_HUMMING_COMPACT_ROW_CAP == 0

    inst = _make_batched_humming_stub()
    with mock.patch.object(inst, "init_humming_moe") as mock_init:
        inst.enable_compact_grouped_contiguous(524288)
        mock_init.assert_called_once()
    assert inst._compact_max_rows == 524288
    assert inst._compact_full_max_rows == 524288
    assert inst.compact_row_cap_is_active() is False

    # Cap larger than full_compact_max_rows clamps cleanly and stays inactive.
    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP", "1000000")
    inst_hi = _make_batched_humming_stub()
    with mock.patch.object(inst_hi, "init_humming_moe"):
        inst_hi.enable_compact_grouped_contiguous(524288)
    assert inst_hi._compact_max_rows == 524288
    assert inst_hi._compact_full_max_rows == 524288
    assert inst_hi.compact_row_cap_is_active() is False

    # Negative cap is rejected explicitly.
    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP", "-1")
    inst_neg = _make_batched_humming_stub()
    with pytest.raises(ValueError, match="VLLM_HUMMING_COMPACT_ROW_CAP"):
        inst_neg.enable_compact_grouped_contiguous(524288)


def test_k31_4p_sm120_c1024_vram_and_chunk_math(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact Kimi-K3.1-Pro 4P EP32 (E=896, W=32, E_local=28, K=16,
    H_routed=3584, I_moe=3072) workspace bytes and 3->2 chunk reduction."""
    gib = 1024**3
    # 16K / TP8 = 2048 local tokens/rank: C=688 -> 3 chunks, C=1024 -> 2 chunks (-33%).
    n_688, _ = plan_adaptive_rdma_chunks(2048, 688, adaptive=False, target_chunks=0)
    n_1024, _ = plan_adaptive_rdma_chunks(2048, 1024, adaptive=False, target_chunks=0)
    assert n_688 == 3
    assert n_1024 == 2

    rows_688 = FlashInferRdmaPrepareAndFinalize.compact_output_rows(
        num_experts=896, world_size=32, capacity=688, top_k=16
    )
    rows_1024 = FlashInferRdmaPrepareAndFinalize.compact_output_rows(
        num_experts=896, world_size=32, capacity=1024, top_k=16
    )
    assert rows_688 == 352_256
    assert rows_1024 == 524_288

    def _humming_pipeline_gib(
        *, cap: int, full_rows: int, can_bypass: bool
    ) -> tuple[float, tuple[int, ...]]:
        monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP", str(cap))
        inst = _make_batched_humming_stub(w13_fused_can_bypass=can_bypass)
        with mock.patch.object(inst, "init_humming_moe"):
            inst.enable_compact_grouped_contiguous(full_rows)
        ws1_s, ws2_s, out_s = inst._workspace_shapes(1024, 16, MoEActivation.SILU)
        elem = torch.bfloat16.itemsize
        common_elems = max(ws1_s[0], out_s[0] * out_s[1])
        total_bytes = (2 * common_elems + ws2_s[0]) * elem
        return total_bytes / gib, out_s

    # 2-slot compact dispatch payload (MXFP8 3584 + UE8M0 112 + src_info 4 = 3700 B/row)
    disp2_1024_gib = 2 * rows_1024 * (3584 + 112 + 4) / gib
    assert disp2_1024_gib == pytest.approx(3.6133, abs=1e-3)

    # Stock uncapped C=1024 (AUTO_GATE=0):
    # Humming 8.547 GiB + 2-slot disp 3.613 = 12.160 GiB
    uncapped_gib, out_uncapped = _humming_pipeline_gib(
        cap=0, full_rows=rows_1024, can_bypass=False
    )
    assert out_uncapped == (524_288, 3584)
    assert uncapped_gib == pytest.approx(8.5469, abs=1e-3)
    assert uncapped_gib + disp2_1024_gib == pytest.approx(12.1602, abs=1e-3)

    # Capped at 65,536 (4x uniform 16,384): saves 7.479 GiB (AUTO_GATE=0)
    cap64k_gib, out_64k = _humming_pipeline_gib(
        cap=65_536, full_rows=rows_1024, can_bypass=False
    )
    assert out_64k == (65_536, 3584)
    assert cap64k_gib == pytest.approx(1.0684, abs=1e-3)
    assert uncapped_gib - cap64k_gib == pytest.approx(7.4785, abs=1e-3)

    # Capped at 131,072 (8x uniform, covers 100% 1-node worst case): saves 6.410 GiB
    cap128k_gib, out_128k = _humming_pipeline_gib(
        cap=131_072, full_rows=rows_1024, can_bypass=False
    )
    assert out_128k == (131_072, 3584)
    assert uncapped_gib - cap128k_gib == pytest.approx(6.4102, abs=1e-3)

    # With AUTO_GATE=1 (bypassable gate_up_output): saves 10.160 GiB at 131,072!
    uncapped_bp_gib, _ = _humming_pipeline_gib(
        cap=0, full_rows=rows_1024, can_bypass=True
    )
    cap128k_bp_gib, _ = _humming_pipeline_gib(
        cap=131_072, full_rows=rows_1024, can_bypass=True
    )
    assert uncapped_bp_gib == pytest.approx(13.5469, abs=1e-3)
    assert uncapped_bp_gib - cap128k_bp_gib == pytest.approx(10.1602, abs=1e-3)


def test_resolve_compact_exec_rows_fast_path_and_cudagraph_warmup_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    1. Zero D2H `.item()` sync when strict CPU upper bound `G * top_k <= cap`.
    2. Mandatory #67 rule: `in_cudagraph_capture_or_warmup()` skips `.item()`
       even when `G * top_k > cap` and stream is NOT capturing (eager warmup).
    3. Eager mode inspects `expert_offsets[-1]` when `G * top_k > cap` and
       computes bucketed dynamic fallback rows on overflow.
    """
    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP", "131072")
    inst = _make_batched_humming_stub()
    with mock.patch.object(inst, "init_humming_moe"):
        inst.enable_compact_grouped_contiguous(524_288)
    assert inst.compact_row_cap_is_active() is True

    class _NoItemTensor(torch.Tensor):
        def item(self):
            raise AssertionError("Unexpected D2H .item() sync on fast/warmup path!")

    poison_offsets = torch.tensor([0, 1000], dtype=torch.int32).as_subclass(
        _NoItemTensor
    )
    topk_ids = torch.zeros((1024, 16), dtype=torch.int32)

    # 1. Single-node 8-GPU probe (G=8192, K=16 -> upper=131,072 <= cap=131,072):
    #    ZERO D2H sync!
    with inst._chunk_global_tokens_override(8192):
        assert (
            inst.resolve_compact_exec_rows(
                expert_offsets=poison_offsets,
                topk_ids=topk_ids,
                full_input_rows=524_288,
            )
            == 131_072
        )

    # 2. 4-node saturated batch (G=32768 -> upper=524,288 > cap=131,072) inside
    #    FULL_DECODE_ONLY CUDA Graph eager warmup (#67): MUST NOT call .item()!
    with (
        inst._chunk_global_tokens_override(32768),
        cudagraph_capture_warmup(CUDAGraphMode.FULL_DECODE_ONLY),
    ):
        assert (
            inst.resolve_compact_exec_rows(
                expert_offsets=poison_offsets,
                topk_ids=topk_ids,
                full_input_rows=524_288,
            )
            == 131_072
        )

    # 3. Normal eager mode when G=32768 (> cap): reads exact offsets[-1].
    with inst._chunk_global_tokens_override(32768):
        # Within cap -> stays at cap.
        ok_offsets = torch.tensor([0, 16_384], dtype=torch.int32)
        assert (
            inst.resolve_compact_exec_rows(
                expert_offsets=ok_offsets,
                topk_ids=topk_ids,
                full_input_rows=524_288,
            )
            == 131_072
        )
        # Exact boundary -> stays at cap.
        eq_offsets = torch.tensor([0, 131_072], dtype=torch.int32)
        assert (
            inst.resolve_compact_exec_rows(
                expert_offsets=eq_offsets,
                topk_ids=topk_ids,
                full_input_rows=524_288,
            )
            == 131_072
        )
        # Overflow -> rounds up in 4096-row buckets, clamped to full_rows.
        ovf_offsets = torch.tensor([0, 131_073], dtype=torch.int32)
        assert (
            inst.resolve_compact_exec_rows(
                expert_offsets=ovf_offsets,
                topk_ids=topk_ids,
                full_input_rows=524_288,
            )
            == 135_168
        )
        # Full saturation -> clamps cleanly to full_rows.
        full_offsets = torch.tensor([0, 524_288], dtype=torch.int32)
        assert (
            inst.resolve_compact_exec_rows(
                expert_offsets=full_offsets,
                topk_ids=topk_ids,
                full_input_rows=524_288,
            )
            == 524_288
        )


def test_batched_humming_input_slicing_and_fallback_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_apply_experts` and `apply_w13_and_prepare_w2` zero-copy slice
    full-size dispatch `hidden_states`/`a1q_scale` to the capped row count,
    auto-grow undersized workspaces, and reject undersized `output` rather than
    writing OOB."""
    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP", "16")
    inst = _make_batched_humming_stub(
        num_experts=4,
        global_num_experts=4,
        max_num_tokens=16,
        num_dispatchers=1,
        hidden_dim=256,
        intermediate_dim=128,
        w13_fused_can_bypass=False,
    )
    with mock.patch.object(inst, "init_humming_moe"):
        inst.enable_compact_grouped_contiguous(64)
    assert inst._compact_max_rows == 16
    assert inst._compact_full_max_rows == 64

    full_inp = torch.empty((64, 256), dtype=torch.float8_e4m3fn)
    full_sc = torch.empty((64, 2), dtype=torch.int32)
    w1_s = torch.empty((4, 1), dtype=torch.uint8)
    w2_s = torch.empty((4, 1), dtype=torch.uint8)
    ids = torch.zeros((8, 6), dtype=torch.int32)  # upper=48 > cap=16

    ws1_s, ws2_s, out_s = inst._workspace_shapes(8, 6, MoEActivation.SILU)
    assert out_s == (16, 256)
    ws1 = torch.empty(ws1_s, dtype=torch.bfloat16)
    ws2 = torch.empty(ws2_s, dtype=torch.bfloat16)
    out = torch.empty(out_s, dtype=torch.bfloat16)

    seen_calls: list[dict[str, Any]] = []

    def _rec_forward(sublayer_name, **kwargs):
        seen_calls.append(
            dict(
                sub=sublayer_name,
                in_shape=tuple(kwargs["inputs"].shape),
                in_ptr=kwargs["inputs"].data_ptr(),
                sc_shape=tuple(kwargs["input_scale"].shape),
                sc_ptr=kwargs["input_scale"].data_ptr(),
                out_shape=tuple(kwargs["outputs"].shape),
            )
        )
        return kwargs["outputs"]

    # 1. Within cap (actual=12 <= 16): zero-copy slice of full_inp/full_sc to 16 rows.
    meta_ok = mk.ExpertTokensMetadata(
        expert_num_tokens=torch.tensor([3, 3, 3, 3], dtype=torch.int32),
        expert_num_tokens_cpu=None,
        expert_offsets=torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32),
    )
    with (
        mock.patch.object(inst, "estimate_local_valid_shape_m", return_value=12),
        mock.patch.object(inst, "humming_forward", side_effect=_rec_forward),
        mock.patch.object(
            inst,
            "process_input",
            side_effect=lambda sub, **kw: (kw["inputs"], kw.get("input_scale"), None),
        ),
    ):
        inst._apply_experts(
            output=out,
            hidden_states=full_inp,
            w1=w1_s,
            w2=w2_s,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            a1q_scale=full_sc,
            workspace13=ws1,
            workspace2=ws2,
            expert_tokens_meta=meta_ok,
            apply_router_weight_on_input=False,
        )
        w2_in, w2_sc, _, _, _ = inst.apply_w13_and_prepare_w2(
            hidden_states=full_inp,
            w1=w1_s,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            a1q_scale=full_sc,
            workspace13=ws1,
            workspace2=ws2,
            expert_tokens_meta=meta_ok,
            apply_router_weight_on_input=False,
        )

    assert len(seen_calls) == 3
    assert seen_calls[0]["in_shape"] == (16, 256)
    assert seen_calls[0]["in_ptr"] == full_inp.data_ptr()  # zero-copy view!
    assert seen_calls[0]["sc_shape"] == (16, 2)
    assert seen_calls[0]["sc_ptr"] == full_sc.data_ptr()
    assert seen_calls[0]["out_shape"] == (16, 128)
    assert seen_calls[1]["in_shape"] == (16, 128)
    assert seen_calls[1]["out_shape"] == (16, 256)
    assert w2_in.shape == (16, 128)
    assert w2_sc is not None and w2_sc.shape == (16, 1)

    # 2. Overflow with undersized `output` (actual=25 > 16) MUST raise, never OOB!
    meta_ovf = mk.ExpertTokensMetadata(
        expert_num_tokens=torch.tensor([10, 5, 5, 5], dtype=torch.int32),
        expert_num_tokens_cpu=None,
        expert_offsets=torch.tensor([0, 10, 15, 20, 25], dtype=torch.int32),
    )
    with (
        mock.patch.object(inst, "estimate_local_valid_shape_m", return_value=25),
        pytest.raises(RuntimeError, match="fewer than required 32 rows"),
    ):
        inst._apply_experts(
            output=out,
            hidden_states=full_inp,
            w1=w1_s,
            w2=w2_s,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            a1q_scale=full_sc,
            workspace13=ws1,
            workspace2=ws2,
            expert_tokens_meta=meta_ovf,
            apply_router_weight_on_input=False,
        )

    # 3. Overflow with grown `output` (32 rows) auto-grows undersized ws1/ws2!
    seen_calls.clear()
    out_32 = torch.empty((32, 256), dtype=torch.bfloat16)
    with (
        mock.patch.object(inst, "estimate_local_valid_shape_m", return_value=25),
        mock.patch.object(inst, "humming_forward", side_effect=_rec_forward),
        mock.patch.object(
            inst,
            "process_input",
            side_effect=lambda sub, **kw: (kw["inputs"], kw.get("input_scale"), None),
        ),
    ):
        inst._apply_experts(
            output=out_32,
            hidden_states=full_inp,
            w1=w1_s,
            w2=w2_s,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            a1q_scale=full_sc,
            workspace13=ws1,
            workspace2=ws2,
            expert_tokens_meta=meta_ovf,
            apply_router_weight_on_input=False,
        )
    assert seen_calls[0]["in_shape"] == (32, 256)
    assert seen_calls[0]["out_shape"] == (32, 128)
    assert seen_calls[1]["out_shape"] == (32, 256)


def test_slice_compact_handle_for_combine_zero_copy() -> None:
    owner = object()
    plan = SimpleNamespace(tokens=8, topk=4, owner=owner)
    src_info = torch.arange(64, dtype=torch.int32)
    ranges = torch.zeros((4, 1), dtype=torch.int64)
    offsets = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    handle = _FlashInferStyleDispatchHandle(
        (src_info, ranges, 16, 256, 4),
        owner=owner,
        precision="nvfp4",
        combine_plan=plan,
        expert_offsets=offsets,
        compact_rows=64,
    )

    # Same row count -> returns original handle untouched.
    assert (
        FlashInferRdmaPrepareAndFinalize._slice_compact_handle_for_combine(handle, 64)
        is handle
    )

    # Capped row count -> zero-copy DispatchHandle view with matching compact_rows.
    sliced = FlashInferRdmaPrepareAndFinalize._slice_compact_handle_for_combine(
        handle, 24
    )
    assert isinstance(sliced, _FlashInferStyleDispatchHandle)
    assert sliced._owner is owner
    assert sliced.precision == "nvfp4"
    assert sliced._combine_plan is plan
    assert sliced.expert_offsets is offsets
    assert sliced.compact_rows == 24
    assert sliced[0].shape == (24,)
    assert sliced[0].data_ptr() == src_info.data_ptr()
    assert torch.equal(sliced[0], src_info[:24])


@pytest.mark.parametrize("num_slots", [2, 3])
def test_chunk_pipeline_compact_row_cap_and_dynamic_fallback_bit_exact(
    monkeypatch: pytest.MonkeyPatch, num_slots: int
) -> None:
    """End-to-end chunk pipeline test exercising:
    - Capped steady-state chunks (zero fallback, handle sliced to cap),
    - Skewed chunk overflowing cap (dynamic partial fallback < full_rows),
    - Worst-case saturated chunk (dynamic fallback == full_rows),
    - Bit-exact equality against independent serial ground truth AND uncapped run!
    """
    torch.manual_seed(2026 + num_slots)
    hidden = 3584
    inter = 3072
    num_experts = 8
    capacity = 16
    top_k = 6
    # Full compact rows = min(8 * 16, 16 * 6) = 96.
    # Cap at 32 so:
    # - Chunk 0 (4 tokens, <= 24 rows): stays inside cap=32 (no fallback).
    # - Chunk 1 (8 tokens, 48 rows): triggers partial fallback -> 64 rows (< 96).
    # - Chunk 2 (16 tokens, 96 rows): triggers full fallback -> 96 rows.
    # - Chunk 3 (3 tokens, 18 rows): back inside cap=32 (reuses locked slot!).
    chunk_sizes = (4, 8, 16, 3)
    total_tokens = sum(chunk_sizes)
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
    expert_mults = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32)
    dummy_w = torch.empty((num_experts, 1), dtype=torch.bfloat16)

    # Independent serial reference.
    out_ref = torch.empty_like(a1)
    for tok in range(total_tokens):
        acc = torch.zeros((hidden,), dtype=torch.float32)
        for k in range(top_k):
            e = int(topk_ids[tok, k].item())
            leaf = (a1[tok].to(torch.float32) * expert_mults[e]).to(torch.bfloat16)
            acc += leaf.to(torch.float32) * float(topk_weights[tok, k].item())
        out_ref[tok] = acc.to(torch.bfloat16)

    def _run_with_cap(
        cap: int,
    ) -> tuple[torch.Tensor, list[_SimStrictFlashInferCompactBuffer], list[int]]:
        monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP", str(cap))
        bufs = tuple(
            _SimStrictFlashInferCompactBuffer(
                capacity=capacity,
                hidden=hidden,
                num_experts=num_experts,
                num_ranks=1,
            )
            for _ in range(num_slots)
        )
        pf = FlashInferRdmaPrepareAndFinalize(
            buffers=bufs,
            max_tokens_per_rank=capacity,
            num_dispatchers=1,
            chunk_pipeline=True,
            compact_dispatch=True,
            experts_per_token=top_k,
        )
        experts = _make_batched_humming_stub(
            num_experts=num_experts,
            global_num_experts=num_experts,
            max_num_tokens=capacity,
            num_dispatchers=1,
            hidden_dim=hidden,
            intermediate_dim=inter,
            w13_fused_can_bypass=False,
        )
        experts.humming_configs = {
            "w13": SimpleNamespace(
                num_experts=num_experts, shape_k=hidden, pad_shape_k=0
            ),
            "w2": SimpleNamespace(
                num_experts=num_experts, shape_k=inter, pad_shape_k=0
            ),
        }
        experts.moe_config = SimpleNamespace(
            in_dtype=torch.bfloat16, experts_per_token=top_k
        )
        seen_out_rows: list[int] = []

        def _fake_humming_forward(sublayer_name, **kwargs):
            inp = kwargs["inputs"]
            out_t = kwargs["outputs"]
            offsets = kwargs["expert_layout"]
            assert inp.size(0) == out_t.size(0)
            if sublayer_name == "w13":
                # Copy input rows directly (pad/slice to inter) for w2 to scale.
                out_t.zero_()
                for e in range(num_experts):
                    lo = int(offsets[e].item())
                    hi = int(offsets[e + 1].item())
                    if hi > lo:
                        out_t[lo:hi, :] = inp[lo:hi, :inter].to(out_t.dtype)
            else:
                seen_out_rows.append(int(out_t.size(0)))
                out_t.zero_()
                # Compute exact expert_mults transform from the chunk's BF16 input
                # stored in `captured_chunk_inputs[-1]`.
                src_bf16 = captured_chunk_inputs[-1]
                for e in range(num_experts):
                    lo = int(offsets[e].item())
                    hi = int(offsets[e + 1].item())
                    if hi > lo:
                        out_t[lo:hi] = (
                            src_bf16[lo:hi].to(torch.float32) * expert_mults[e]
                        ).to(torch.bfloat16)
            return out_t

        captured_chunk_inputs: list[torch.Tensor] = []

        def _fake_process_input(sublayer_name, **kwargs):
            if sublayer_name == "w13":
                captured_chunk_inputs.append(kwargs["inputs"])
            return kwargs["inputs"], kwargs.get("input_scale"), None

        with (
            mock.patch.object(experts, "init_humming_moe"),
            mock.patch.object(experts, "estimate_local_valid_shape_m", return_value=16),
            mock.patch.object(
                experts, "humming_forward", side_effect=_fake_humming_forward
            ),
            mock.patch.object(
                experts, "process_input", side_effect=_fake_process_input
            ),
        ):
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
                num_chunks=len(chunk_sizes),
                chunk_sizes=chunk_sizes,
            )
        return res, list(bufs), seen_out_rows

    out_uncapped, _, uncapped_rows = _run_with_cap(0)
    out_capped, capped_bufs, capped_rows = _run_with_cap(32)

    assert torch.equal(out_uncapped, out_ref)
    assert torch.equal(out_capped, out_ref)
    assert uncapped_rows == [96, 96, 96, 96]
    # Chunk 0 (24 rows) -> cap 32; Chunk 1 (48 rows) -> fallback 64;
    # Chunk 2 (96 rows) -> fallback 96; Chunk 3 (18 rows) -> back to cap 32!
    assert capped_rows == [32, 64, 96, 32]
    all_comb_rows = [c["x_rows"] for b in capped_bufs for c in b.combine_calls]
    assert sorted(all_comb_rows) == sorted([32, 64, 96, 32])


def test_modular_kernel_monolithic_compact_cap_overflow_bypasses_locked_wm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify monolithic `FusedMoEKernelModularImpl._fused_experts` + `finalize`
    uses locked `_allocate_buffers` when within cap and allocates standalone
    fallback (without calling `_allocate_buffers`) on overflow, matching serial
    ground truth bit-for-bit."""
    torch.manual_seed(77)
    monkeypatch.setenv("VLLM_HUMMING_COMPACT_ROW_CAP", "16")
    hidden, inter, num_experts, capacity, top_k = 3584, 3072, 8, 8, 6
    bufs = tuple(
        _SimStrictFlashInferCompactBuffer(
            capacity=capacity, hidden=hidden, num_experts=num_experts, num_ranks=1
        )
        for _ in range(2)
    )
    buf = bufs[0]
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=capacity,
        num_dispatchers=1,
        chunk_pipeline=True,
        compact_dispatch=True,
        experts_per_token=top_k,
    )
    experts = _make_batched_humming_stub(
        num_experts=num_experts,
        global_num_experts=num_experts,
        max_num_tokens=capacity,
        num_dispatchers=1,
        hidden_dim=hidden,
        intermediate_dim=inter,
        w13_fused_can_bypass=False,
    )
    experts.humming_configs = {
        "w13": SimpleNamespace(num_experts=num_experts, shape_k=hidden, pad_shape_k=0),
        "w2": SimpleNamespace(num_experts=num_experts, shape_k=inter, pad_shape_k=0),
    }
    experts.moe_config = SimpleNamespace(
        in_dtype=torch.bfloat16, experts_per_token=top_k
    )
    with mock.patch.object(experts, "init_humming_moe"):
        pf.post_init_setup(experts)
    assert experts._compact_max_rows == 16
    assert experts._compact_full_max_rows == 48

    expert_mults = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32)
    dummy_w = torch.empty((num_experts, 1), dtype=torch.bfloat16)

    kernel = object.__new__(mk.FusedMoEKernelModularImpl)
    kernel.prepare_finalize = pf
    kernel.fused_experts = experts
    kernel.moe_parallel_config = SimpleNamespace(use_passthrough_all2all=False)

    alloc_buf_calls = 0
    orig_allocate_buffers = mk.FusedMoEKernelModularImpl._allocate_buffers

    def _counting_alloc(*args, **kwargs):
        nonlocal alloc_buf_calls
        alloc_buf_calls += 1
        return orig_allocate_buffers(kernel, *args, **kwargs)

    captured_in: list[torch.Tensor] = []

    def _fake_fwd(sub, **kwargs):
        inp = kwargs["inputs"]
        out_t = kwargs["outputs"]
        offsets = kwargs["expert_layout"]
        assert inp.size(0) == out_t.size(0)
        if sub == "w2":
            out_t.zero_()
            src_bf16 = captured_in[-1]
            for e in range(num_experts):
                lo, hi = int(offsets[e].item()), int(offsets[e + 1].item())
                if hi > lo:
                    out_t[lo:hi] = (
                        src_bf16[lo:hi].to(torch.float32) * expert_mults[e]
                    ).to(torch.bfloat16)
        return out_t

    def _run_batch(num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
        ids = torch.stack(
            [
                torch.randperm(num_experts, dtype=torch.int32)[:top_k]
                for _ in range(num_tokens)
            ]
        )
        wts = torch.softmax(torch.randn((num_tokens, top_k), dtype=torch.float32), -1)
        ref = torch.empty_like(a1)
        for tok in range(num_tokens):
            acc = torch.zeros((hidden,), dtype=torch.float32)
            for k in range(top_k):
                e = int(ids[tok, k].item())
                leaf = (a1[tok].to(torch.float32) * expert_mults[e]).to(torch.bfloat16)
                acc += leaf.to(torch.float32) * float(wts[tok, k].item())
            ref[tok] = acc.to(torch.bfloat16)

        a1q, a1q_sc, meta, _, _ = pf.prepare(
            a1,
            wts,
            ids,
            num_experts,
            None,
            False,
            FUSED_MOE_UNQUANTIZED_CONFIG,
            defer_input_quant=True,
        )
        with (
            mock.patch.object(kernel, "_allocate_buffers", side_effect=_counting_alloc),
            mock.patch.object(experts, "estimate_local_valid_shape_m", return_value=16),
            mock.patch.object(experts, "humming_forward", side_effect=_fake_fwd),
            mock.patch.object(
                experts,
                "process_input",
                side_effect=lambda sub, **kw: (
                    captured_in.append(kw["inputs"]) if sub == "w13" else None,
                    (kw["inputs"], kw.get("input_scale"), None),
                )[1],
            ),
        ):
            fused_out = kernel._fused_experts(
                in_dtype=torch.bfloat16,
                a1q=a1q,
                a1q_scale=a1q_sc,
                w1=dummy_w,
                w2=dummy_w,
                topk_weights=wts,
                topk_ids=ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                local_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
                expert_tokens_meta=meta,
            )
        assert isinstance(fused_out, torch.Tensor)
        out = torch.empty_like(a1)
        pf.finalize(out, fused_out, wts, ids, False, TopKWeightAndReduceDelegate())
        return out, ref

    # 1. 2 tokens (12 rows <= cap=16): uses normal `_allocate_buffers`.
    out_small, ref_small = _run_batch(2)
    assert torch.equal(out_small, ref_small)
    assert alloc_buf_calls == 1
    assert buf.combine_calls[-1]["x_rows"] == 16

    # 2. 5 tokens (30 rows > cap=16): bypasses locked `_allocate_buffers`
    #    and allocates standalone 32-row fallback!
    out_ovf, ref_ovf = _run_batch(5)
    assert torch.equal(out_ovf, ref_ovf)
    assert alloc_buf_calls == 1  # NOT incremented!
    assert buf.combine_calls[-1]["x_rows"] == 32
