# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DeepseekV32Attention dcp_q_replicate and ag_rs v_up_proj_combine."""

from __future__ import annotations

import functools
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.device_communicators.pcie_ipc_envelope import EnvelopeDecision
from vllm.model_executor.layers.attention.sparse_mla_attention import DCPPrefillGather
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    DCPGroupColumnParallelLinear,
)
from vllm.models.deepseek_v32 import attention as v32_attn_mod
from vllm.models.deepseek_v32.amd.rocm import DeepseekV32MLAAttention
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.v1.attention.ops import dcp
from vllm.v1.attention.ops.dcp_combine_policy import default_v_first_preferred
from vllm.v1.attention.ops.dcp_comm_calibration import (
    calibrate_dcp_combine_policy,
    warmup_dcp_combine_policy,
)


def _cpu_correct_attn_out(
    out: torch.Tensor,
    lses: torch.Tensor,
    cp_rank: int,
    ctx: object,
    is_lse_base_on_e: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU mirror of `CorrectAttnCPOutKernel` for multi-rank simulation."""
    del ctx
    lses_f32 = lses.float()
    lses_clean = torch.where(
        torch.isnan(lses_f32) | (lses_f32 == float("inf")),
        torch.full_like(lses_f32, float("-inf")),
        lses_f32,
    )
    lse_max = lses_clean.max(dim=0).values
    lse_max = torch.where(lse_max == float("-inf"), torch.zeros_like(lse_max), lse_max)
    shifted = lses_clean - lse_max.unsqueeze(0)
    if is_lse_base_on_e:
        global_lse = torch.log(torch.exp(shifted).sum(dim=0)) + lse_max
    else:
        global_lse = torch.log2(torch.exp2(shifted).sum(dim=0)) + lse_max

    diff = lses_f32[cp_rank] - global_lse
    diff = torch.where(
        torch.isnan(diff) | (diff == float("inf")),
        torch.full_like(diff, float("-inf")),
        diff,
    )
    factor = torch.exp(diff) if is_lse_base_on_e else torch.exp2(diff)
    scaled = out.float() * factor.unsqueeze(-1)
    scaled = torch.where(factor.unsqueeze(-1) == 0.0, 0.0, scaled)
    out.copy_(scaled.to(out.dtype))
    return out, global_lse


class _SimulatedDCPMesh:
    """In-process multi-rank DCP group that executes real AG+RS collectives on CPU."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lse_all_ranks: list[torch.Tensor] = []
        self._rs_inputs: list[torch.Tensor] = []
        self.rs_head_dims: list[int] = []
        self.rs_dims: list[int] = []

    def run_all_ranks(
        self,
        outs_per_rank: list[torch.Tensor],
        lses_per_rank: list[torch.Tensor],
        fn,
    ) -> list[torch.Tensor]:
        """Run a two-phase AG(lse) -> RS(out) collective across all ranks."""
        # Phase 1: mask and collect every rank's LSE before all-gather.
        self._lse_all_ranks = []
        prepared_lses: list[torch.Tensor] = []
        for rank in range(self.world_size):
            lse = lses_per_rank[rank].clone()
            prepared_lses.append(lse)

        # Evaluate rank 0..N-1 in lockstep at the two collective barriers by
        # capturing all-gathered LSE first and then running reduce-scatter.
        gathered_lses: list[torch.Tensor | None] = [None] * self.world_size
        rs_buffers: list[torch.Tensor | None] = [None] * self.world_size

        class _BarrierGroup:
            def __init__(self, rank: int, phase: int) -> None:
                self.world_size = mesh.world_size
                self.rank_in_group = rank
                self._phase = phase

            def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0
                if self._phase == 0:
                    gathered_lses[self.rank_in_group] = tensor.clone()
                    # Return dummy shaped tensor during phase 0 capture.
                    return tensor.repeat(self.world_size, *([1] * (tensor.ndim - 1)))
                assert all(t is not None for t in gathered_lses)
                return torch.cat([t for t in gathered_lses if t is not None], dim=0)

            def reduce_scatter(
                self, tensor: torch.Tensor, dim: int = 1
            ) -> torch.Tensor:
                assert dim in (0, 1)
                if self._phase == 0:
                    return tensor.narrow(
                        dim, 0, tensor.shape[dim] // self.world_size
                    ).contiguous()
                if self._phase == 1:
                    rs_buffers[self.rank_in_group] = tensor.clone()
                    return tensor.narrow(
                        dim, 0, tensor.shape[dim] // self.world_size
                    ).contiguous()
                mesh.rs_head_dims.append(tensor.shape[-1])
                mesh.rs_dims.append(dim)
                assert all(t is not None for t in rs_buffers)
                total = sum(t.float() for t in rs_buffers if t is not None).to(
                    tensor.dtype
                )
                heads = total.shape[dim] // self.world_size
                return total.narrow(dim, self.rank_in_group * heads, heads).contiguous()

        mesh = self
        # Phase 0: collect masked LSE from every rank.
        for r in range(self.world_size):
            fn(
                r,
                _BarrierGroup(r, 0),
                outs_per_rank[r].clone(),
                prepared_lses[r].clone(),
            )
        # Phase 1: collect weighted partial outputs from every rank.
        for r in range(self.world_size):
            fn(
                r,
                _BarrierGroup(r, 1),
                outs_per_rank[r].clone(),
                prepared_lses[r].clone(),
            )
        # Phase 2: perform exact reduce-scatter and return every rank's output.
        return [
            fn(
                r,
                _BarrierGroup(r, 2),
                outs_per_rank[r].clone(),
                prepared_lses[r].clone(),
            )
            for r in range(self.world_size)
        ]


@pytest.mark.parametrize("batch_tokens", [1, 8, 15, 16, 24])
@pytest.mark.parametrize("is_base_e", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_empty_shards", [False, True])
def test_cp_lse_ag_out_rs_v_up_proj_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    batch_tokens: int,
    is_base_e: bool,
    dtype: torch.dtype,
    with_empty_shards: bool,
) -> None:
    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )

    world_size = 4
    heads_per_rank = 4
    total_heads = world_size * heads_per_rank
    kv_lora_rank = 512
    v_head_dim = 256

    gen = torch.Generator().manual_seed(
        100
        + batch_tokens
        + (1000 if is_base_e else 0)
        + (50 if with_empty_shards else 0)
    )
    outs_per_rank = [
        torch.randn(
            (batch_tokens, total_heads, kv_lora_rank),
            generator=gen,
            dtype=dtype,
        )
        * 0.1
        for _ in range(world_size)
    ]
    lses_per_rank = [
        torch.randn((batch_tokens, total_heads), generator=gen, dtype=torch.float32)
        for _ in range(world_size)
    ]
    w_uv = (
        torch.randn((total_heads, kv_lora_rank, v_head_dim), generator=gen, dtype=dtype)
        * 0.05
    )

    seq_lens_per_rank: list[torch.Tensor | None] = [None] * world_size
    query_start_loc: torch.Tensor | None = None
    if with_empty_shards:
        # Treat each token as one request; mark rank 0 empty on even rows and
        # ranks 1..2 empty on row 0 so empty-shard masking is exercised across
        # both partial and single-surviving-rank cases.
        query_start_loc = torch.arange(batch_tokens + 1, dtype=torch.int32)
        for r in range(world_size):
            sl = torch.full((batch_tokens,), 10 + r, dtype=torch.int32)
            if r == 0:
                sl[::2] = 0
            elif r in (1, 2):
                sl[0] = 0
            seq_lens_per_rank[r] = sl

    # Reference: cp_lse_ag_out_rs over L=512, then local W_UV BMM.
    ref_mesh = _SimulatedDCPMesh(world_size)

    def _run_ref(rank: int, group: Any, attn_out: torch.Tensor, lse: torch.Tensor):
        latent = dcp.cp_lse_ag_out_rs(
            attn_out,
            lse,
            cp_group=group,
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[rank],
            query_start_loc=query_start_loc,
        )
        assert isinstance(latent, torch.Tensor)
        out = torch.empty((batch_tokens, heads_per_rank * v_head_dim), dtype=dtype)
        w_local = w_uv[rank * heads_per_rank : (rank + 1) * heads_per_rank]
        torch.bmm(
            latent.transpose(0, 1),
            w_local,
            out=out.view(batch_tokens, heads_per_rank, v_head_dim).transpose(0, 1),
        )
        return out

    ref_outputs = ref_mesh.run_all_ranks(outs_per_rank, lses_per_rank, _run_ref)

    # Candidate: cp_lse_ag_out_rs_v_up_proj with custom combine_fn tracking.
    cand_mesh = _SimulatedDCPMesh(world_size)
    combine_fn_calls = 0

    def _run_cand(rank: int, group: Any, attn_out: torch.Tensor, lse: torch.Tensor):
        nonlocal combine_fn_calls

        def _tracked_combine(
            partial_out: torch.Tensor,
            partial_lse: torch.Tensor,
            *,
            seq_lens: torch.Tensor | None = None,
            query_start_loc: torch.Tensor | None = None,
        ) -> torch.Tensor:
            nonlocal combine_fn_calls
            combine_fn_calls += 1
            res = dcp.cp_lse_ag_out_rs(
                partial_out,
                partial_lse,
                cp_group=group,
                is_lse_base_on_e=is_base_e,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
            )
            assert isinstance(res, torch.Tensor)
            return res

        out = torch.empty((batch_tokens, heads_per_rank * v_head_dim), dtype=dtype)
        dcp.cp_lse_ag_out_rs_v_up_proj(
            attn_out,
            lse,
            w_uv,
            out,
            cp_group=group,
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[rank],
            query_start_loc=query_start_loc,
            combine_fn=_tracked_combine,
        )
        return out

    cand_outputs = cand_mesh.run_all_ranks(outs_per_rank, lses_per_rank, _run_cand)

    if not default_v_first_preferred(
        num_tokens=batch_tokens, head_dim_l=kv_lora_rank, v_head_dim=v_head_dim
    ):
        assert combine_fn_calls > 0
        assert cand_mesh.rs_head_dims == [kv_lora_rank] * world_size
        assert cand_mesh.rs_dims == [1] * world_size
    else:
        assert combine_fn_calls == 0
        assert cand_mesh.rs_head_dims == [v_head_dim] * world_size
        assert cand_mesh.rs_dims == [0] * world_size

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    for rank in range(world_size):
        torch.testing.assert_close(
            cand_outputs[rank], ref_outputs[rank], atol=atol, rtol=rtol
        )


def test_ag_rs_v_up_proj_zero_copy_dim0_hits_pcie_ipc_2048_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part 3: `ag_rs_v_first` keeps BMM output contiguous `[H, B, V]`, runs
    `CudaCommunicator.reduce_scatter(dim=0)` with ZERO input/output copy, hits
    FlashInfer PCIe IPC `rs_widths=(2048,)`, and matches reference bit-for-bit."""
    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )
    world_size, h_local, b, dim_l, dim_v = 8, 8, 24, 512, 256
    total_h = world_size * h_local
    rank = 3

    gen = torch.Generator().manual_seed(77)
    partial_out = torch.randn((b, total_h, dim_l), generator=gen, dtype=torch.bfloat16)
    partial_lse = torch.randn((b, total_h), generator=gen, dtype=torch.float32)
    w_uv = torch.randn((total_h, dim_l, dim_v), generator=gen, dtype=torch.bfloat16)

    seen_rs_inputs: list[tuple[tuple[int, ...], int]] = []
    rs_output_ptrs: list[int] = []
    rs_comm = Mock()
    rs_comm.should_use_reduce_scatter.side_effect = lambda t, **_kw: (
        tuple(t.shape) == (world_size * b, h_local * dim_v)
    )

    def _fake_ipc_rs(rs_input: torch.Tensor) -> torch.Tensor:
        seen_rs_inputs.append((tuple(rs_input.shape), rs_input.data_ptr()))
        # Sum identical shards across world_size ranks: rank's slice * world_size.
        shard = (
            rs_input.view(world_size, b, h_local * dim_v)[rank] * world_size
        ).contiguous()
        rs_output_ptrs.append(shard.data_ptr())
        return shard

    rs_comm.reduce_scatter.side_effect = _fake_ipc_rs

    cuda_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    cuda_comm.world_size = world_size
    cuda_comm.pcie_dma_ring = None
    cuda_comm.pynccl_comm = Mock(disabled=False)
    cuda_comm.fi_pcie_ipc_ar_comm = rs_comm
    cuda_comm.pcie = cuda_communicator.PcieCollectiveRouter(
        world_size, ipc_all_reduce=rs_comm
    )

    call_records: list[tuple[int, int, int]] = []

    class _Group:
        rank_in_group = rank

        def __init__(self) -> None:
            self.world_size = world_size

        def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
            return tensor.repeat(world_size, *([1] * (tensor.ndim - 1)))

        def reduce_scatter(self, tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
            out_t = cuda_comm.reduce_scatter(tensor, dim=dim)
            call_records.append((dim, tensor.data_ptr(), out_t.data_ptr()))
            return out_t

    out = torch.empty((b, h_local * dim_v), dtype=torch.bfloat16)
    dcp.cp_lse_ag_out_rs_v_up_proj(
        partial_out,
        partial_lse,
        w_uv,
        out,
        cp_group=_Group(),  # type: ignore[arg-type]
        is_lse_base_on_e=True,
    )

    assert len(call_records) == 1
    rs_dim, in_ptr, out_ptr = call_records[0]
    assert rs_dim == 0
    assert seen_rs_inputs == [((world_size * b, h_local * dim_v), in_ptr)]
    assert rs_output_ptrs == [out_ptr]
    cuda_comm.pynccl_comm.reduce_scatter.assert_not_called()

    # Verify bit-exact equivalence against reference: all ranks identical =>
    # global weight = 1/world_size, summed across world_size ranks => exact
    # (partial_out @ w_uv) scaled by (1/N) * N.
    ref_hbv = torch.bmm(partial_out.transpose(0, 1), w_uv)
    lses = partial_lse.unsqueeze(0).repeat(world_size, 1, 1)
    ref_scaled, _ = _cpu_correct_attn_out(
        ref_hbv.transpose(0, 1), lses, rank, None, is_lse_base_on_e=True
    )
    ref_local = (
        ref_scaled[:, rank * h_local : (rank + 1) * h_local, :] * world_size
    ).reshape(b, h_local * dim_v)
    assert torch.equal(out, ref_local)


def test_dcp_combine_policy_3way_dispatch_and_calibration_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Part 2: Calibrated `DCPCombinePolicy` unifies 3-way ag_rs dispatch
    (`b12x_latent` / `ag_rs_v_first` / `ag_rs_latent`), eliminates B=16
    off-by-one, persists to disk, and invalidates on env/cap changes."""
    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )
    monkeypatch.setattr(dcp, "dbo_enabled", lambda _s=None: False)

    world_size, h_local, dim_l, dim_v = 4, 2, 32, 16
    total_h = world_size * h_local

    class _MockB12x:
        max_batch_size = 32

        def should_combine(self, po, lse):
            return 0 < po.shape[0] <= self.max_batch_size

        def lse_reduce_scatter(self, po, lse, *, is_lse_base_on_e=True):
            calls.append(("b12x", po.shape[0]))
            return po[:, :h_local, :].clone()

    class _MockGroup:
        world_size = 4
        rank_in_group = 0
        ranks = [0, 1, 2, 3]
        cpu_group = None
        device_communicator = SimpleNamespace(
            fi_pcie_ipc_ar_comm=SimpleNamespace(
                disabled=False, rs_workspace=object(), rs_max_rows={32: 64}
            ),
            fi_pcie_ipc_ag_comm=None,
        )

        def all_gather(self, t, dim=0):
            return t.repeat(self.world_size, *([1] * (t.ndim - 1)))

        def reduce_scatter(self, t, dim=1):
            calls.append((f"rs_d{dim}_w{t.shape[-1]}", t.shape[1 if dim == 0 else 0]))
            return t.narrow(dim, 0, t.shape[dim] // self.world_size).contiguous()

    calls: list[tuple[str, int]] = []
    group = _MockGroup()
    b12x = _MockB12x()
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_b12x_pcie_dcp_a2a", lambda *a, **k: b12x)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)

    mgr = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=h_local,
        query_head_dim=dim_l,
        output_head_dim=dim_l,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=dim_v,
    )
    assert mgr.v_up_proj_combine is not None

    # Synthetic timing:
    # - B <= 16: b12x_latent wins (15 us)
    # - 16 < B <= 48: ag_rs_v_first wins (25 us)
    # - B > 48: ag_rs_latent wins (20 us)
    timer_count = 0

    def _timer(fn, _dev):
        nonlocal timer_count
        timer_count += 1
        before = len(calls)
        fn()
        ran = calls[before:]
        tag, batch = ran[-1]
        if tag == "b12x":
            return 15.0 if batch <= 16 else 80.0
        if tag == f"rs_d0_w{dim_v}":
            return 25.0 if batch <= 48 else 60.0
        return 40.0 if batch <= 48 else 20.0

    calibrate_dcp_combine_policy(
        mgr, capture_sizes=[1, 8, 16, 24, 32, 48, 64], cache_dir=tmp_path, timer=_timer
    )
    assert mgr.policy.calibrated
    assert timer_count > 0

    # Verify B=16 uses b12x_latent (no off-by-one!), B=24 uses ag_rs_v_first,
    # B=64 uses ag_rs_latent (and falls back cleanly above b12x.max_batch_size=32).
    w_uv = torch.zeros((total_h, dim_l, dim_v), dtype=torch.bfloat16)
    for b, expected_tag in (
        (16, "b12x"),
        (24, f"rs_d0_w{dim_v}"),
        (64, f"rs_d1_w{dim_l}"),
    ):
        calls.clear()
        out = torch.empty((b, h_local * dim_v), dtype=torch.bfloat16)
        mgr.v_up_proj_combine(
            torch.zeros((b, total_h, dim_l), dtype=torch.bfloat16),
            torch.zeros((b, total_h), dtype=torch.float32),
            w_uv,
            out,
        )
        assert calls == [(expected_tag, b)]

    # Second calibration hits disk cache with ZERO timer calls.
    before_hit = timer_count
    mgr2 = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=h_local,
        query_head_dim=dim_l,
        output_head_dim=dim_l,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=dim_v,
    )
    calibrate_dcp_combine_policy(
        mgr2, capture_sizes=[1, 8, 16, 24, 32, 48, 64], cache_dir=tmp_path, timer=_timer
    )
    assert timer_count == before_hit
    assert mgr2.policy.select_ag_rs_v_up_proj(16) == "b12x_latent"
    assert mgr2.policy.select_ag_rs_v_up_proj(24) == "ag_rs_v_first"
    assert mgr2.policy.select_ag_rs_v_up_proj(64, allow_b12x=False) == "ag_rs_latent"

    # Changing fi_pcie_ipc_rs_caps invalidates cache and re-runs calibration.
    group.device_communicator.fi_pcie_ipc_ar_comm.rs_max_rows = {32: 128}
    calibrate_dcp_combine_policy(
        mgr2, capture_sizes=[1, 8, 16, 24, 32, 48, 64], cache_dir=tmp_path, timer=_timer
    )
    assert timer_count > before_hit


def test_dcp_calibration_cudagraph_stream_nesting_v2_schema_and_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    """CUDA-graph calibration enters `torch.cuda.stream` outside `comm.capture()`,
    probes 20 & 40 directly, invalidates schema v1 caches, persists timings_us,
    and emits rank-0 per-bucket timing logs."""
    import json
    import logging

    from vllm.v1.attention.ops import dcp_comm_calibration as cal_mod

    assert cal_mod.DCP_POLICY_CACHE_SCHEMA_VERSION == 2
    assert 20 in cal_mod._DCP_PROBE_TOKENS
    assert 40 in cal_mod._DCP_PROBE_TOKENS

    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    monkeypatch.delenv("NCCL_NET_DISABLE_INTRA", raising=False)
    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )
    monkeypatch.setattr(dcp, "dbo_enabled", lambda _s=None: False)

    h_local, dim_l, dim_v = 2, 32, 16
    order: list[str] = []
    calls: list[tuple[str, int]] = []

    @contextmanager
    def _rec_ctx(tag: str):
        order.append(f"enter:{tag}")
        try:
            yield
        finally:
            order.append(f"exit:{tag}")

    class _MockB12x:
        max_batch_size = 64

        def should_combine(self, po, lse):
            return 0 < po.shape[0] <= self.max_batch_size

        def lse_reduce_scatter(self, po, lse, *, is_lse_base_on_e=True):
            calls.append(("b12x", po.shape[0]))
            return po[:, :h_local, :].clone()

    class _MockGroup:
        world_size = 4
        rank_in_group = 0
        ranks = [0, 1, 2, 3]
        cpu_group = None
        device_communicator = SimpleNamespace(
            fi_pcie_ipc_ar_comm=SimpleNamespace(
                disabled=False,
                rs_workspace=object(),
                rs_max_rows={32: 64},
                capture=lambda: _rec_ctx("ar_capture"),
            ),
            fi_pcie_ipc_ag_comm=SimpleNamespace(
                disabled=False,
                workspace=object(),
                max_rows={128: 64},
                capture=lambda: _rec_ctx("ag_capture"),
            ),
        )

        def all_gather(self, t, dim=0):
            return t.repeat(self.world_size, *([1] * (t.ndim - 1)))

        def reduce_scatter(self, t, dim=1):
            calls.append((f"rs_d{dim}_w{t.shape[-1]}", t.shape[1 if dim == 0 else 0]))
            return t.narrow(dim, 0, t.shape[dim] // self.world_size).contiguous()

    group = _MockGroup()
    b12x = _MockB12x()
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_b12x_pcie_dcp_a2a", lambda *a, **k: b12x)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)

    mgr = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=h_local,
        query_head_dim=dim_l,
        output_head_dim=dim_l,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=dim_v,
    )

    # Simulate a CUDA device while allocating tensors on CPU.
    fake_cuda = SimpleNamespace(type="cuda")
    mgr.device = fake_cuda  # type: ignore[assignment]
    orig_zeros = torch.zeros
    orig_empty = torch.empty

    def _cpu_zeros(*args, **kwargs):
        if kwargs.get("device") is fake_cuda:
            kwargs["device"] = torch.device("cpu")
        return orig_zeros(*args, **kwargs)

    def _cpu_empty(*args, **kwargs):
        if kwargs.get("device") is fake_cuda:
            kwargs["device"] = torch.device("cpu")
        return orig_empty(*args, **kwargs)

    fake_curr_stream = SimpleNamespace(name="curr")

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_stream(self, other):
            assert other is fake_curr_stream
            order.append("wait_stream")

    fake_stream_holder: list[_FakeStream] = []

    def _make_stream(device=None):
        s = _FakeStream(device=device)
        fake_stream_holder.append(s)
        return s

    cg_calls: list[tuple[Any, Any]] = []

    def _fake_cg_timer(fn, _dev, *, capture_stream=None, graph_pool=None):
        cg_calls.append((capture_stream, graph_pool))
        before = len(calls)
        fn()
        tag, batch = calls[before:][-1]
        # Under CUDA Graph replay, ag_rs_v_first beats b12x starting at T=20.
        if tag == "b12x":
            return 25.0 if batch <= 16 else 45.0
        if tag == f"rs_d0_w{dim_v}":
            return 35.0 if batch <= 16 else 30.0
        return 50.0

    monkeypatch.setattr(torch, "zeros", _cpu_zeros)
    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "Fake-6000D")
    monkeypatch.setattr(torch.cuda, "Stream", _make_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: fake_curr_stream)
    monkeypatch.setattr(
        torch.cuda,
        "stream",
        lambda s: _rec_ctx(f"cuda_stream:{s is fake_stream_holder[0]}"),
    )
    monkeypatch.setattr(
        torch.cuda,
        "graph_pool_handle",
        lambda: (_ for _ in ()).throw(
            AssertionError("shared graph_pool_handle must not be reused across graphs")
        ),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: order.append("empty_cache")
    )
    monkeypatch.setattr(cal_mod, "time_cuda_op_cudagraph", _fake_cg_timer)

    # Plant a stale schema-v1 cache entry and verify schema-v2 ignores it.
    cache_file = tmp_path / "dcp_combine_policy_0-1-2-3.json"
    cache_file.write_text(
        json.dumps({"dcp_combine:stale": {"key": {"schema_version": 1}, "policy": {}}}),
        encoding="utf-8",
    )

    with caplog.at_level(logging.INFO, logger=cal_mod.__name__):
        calibrate_dcp_combine_policy(mgr, capture_sizes=[1, 16, 48], cache_dir=tmp_path)

    # Exact LIFO nesting: cuda_stream wraps comm.capture() so workspaces rebind cleanly,
    # followed by empty_cache() once temporary calibration graphs are released.
    assert order == [
        "wait_stream",
        "enter:cuda_stream:True",
        "enter:ar_capture",
        "enter:ag_capture",
        "exit:ag_capture",
        "exit:ar_capture",
        "exit:cuda_stream:True",
        "empty_cache",
    ]
    assert len(cg_calls) > 0
    assert all(s is fake_stream_holder[0] and p is None for s, p in cg_calls)
    assert mgr.policy.select_ag_rs_v_up_proj(16) == "b12x_latent"
    assert mgr.policy.select_ag_rs_v_up_proj(20) == "ag_rs_v_first"
    assert mgr.policy.select_ag_rs_v_up_proj(40) == "ag_rs_v_first"

    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    v2_entries = [
        v for v in saved.values() if v.get("key", {}).get("schema_version") == 2
    ]
    assert len(v2_entries) == 1
    entry = v2_entries[0]
    assert 20 in entry["key"]["probe_tokens"]
    assert 40 in entry["key"]["probe_tokens"]
    assert entry["timings_us"]["ag_rs_v_up_proj"]["20"]["winner"] == "ag_rs_v_first"
    assert entry["timings_us"]["ag_rs_v_up_proj"]["40"]["winner"] == "ag_rs_v_first"
    assert any(
        "cudagraph=True" in rec.message
        and "20: {v_first=30.0us, latent=50.0us, b12x=45.0us -> ag_rs_v_first}"
        in rec.message
        and "40: {v_first=30.0us, latent=50.0us, b12x=45.0us -> ag_rs_v_first}"
        in rec.message
        for rec in caplog.records
    )


def test_warmup_dcp_combine_policy_deduplicates_layers_and_calibrates_a2a(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """`warmup_dcp_combine_policy` calibrates once per unique geometry and
    propagates the calibrated policy to all matching layers (including a2a)."""
    group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        ranks=[0, 1, 2, 3],
        cpu_group=None,
        device_group=object(),
        device_communicator=None,
    )
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_b12x_pcie_dcp_a2a", lambda *a, **k: None)

    seen_a2a_dims: list[tuple[int, int]] = []

    def _fake_a2a(po, lse, cp_group, *, is_lse_base_on_e=True, out=None, **_kw):
        seen_a2a_dims.append((po.shape[0], po.shape[2]))
        if out is not None:
            return out
        return po[:, : po.shape[1] // cp_group.world_size, :].clone()

    monkeypatch.setattr(dcp, "dcp_a2a_lse_reduce", _fake_a2a)

    def _make_layer():
        mgr = dcp.MLADCPManager(
            vllm_config=_make_manager_vllm_config(dcp_comm_backend="a2a"),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            num_heads=2,
            query_head_dim=32,
            output_head_dim=32,
            query_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            padded_num_heads=None,
            is_lse_base_on_e=True,
            use_pcp=False,
            dcp_q_replicate=True,
            v_head_dim=16,
        )

        class _Layer(torch.nn.Module):
            dcp_manager = mgr

        return _Layer()

    layer0, layer1 = _make_layer(), _make_layer()
    # Mark device type check bypassed via monkeypatch on calibration helper.
    cal_calls = 0

    def _timer(fn, _dev):
        before = len(seen_a2a_dims)
        fn()
        batch, dim = seen_a2a_dims[before]
        # latent_first wins for B <= 8, v_first wins for B > 8.
        if dim == 16:
            return 30.0 if batch <= 8 else 15.0
        return 20.0 if batch <= 8 else 40.0

    from vllm.v1.attention.ops import dcp_comm_calibration as cal_mod

    orig_cal = cal_mod.calibrate_dcp_combine_policy

    def _wrapped_cal(mgr, **kwargs):
        nonlocal cal_calls
        cal_calls += 1
        return orig_cal(mgr, cache_dir=tmp_path, timer=_timer, **kwargs)

    monkeypatch.setattr(cal_mod, "calibrate_dcp_combine_policy", _wrapped_cal)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # Pretend device.type == "cuda" only for discovery filter, keep CPU tensors.
    layer0.dcp_manager.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]
    layer1.dcp_manager.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]

    def _cal_on_cpu(mgr, **kw):
        mgr.device = torch.device("cpu")
        return _wrapped_cal(mgr, **kw)

    monkeypatch.setattr(cal_mod, "calibrate_dcp_combine_policy", _cal_on_cpu)

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[1, 4, 8, 16, 32]
            )
        ),
        model_runner=SimpleNamespace(
            model=torch.nn.Sequential(layer0, layer1), speculator=None
        ),
    )
    warmup_dcp_combine_policy(worker)  # type: ignore[arg-type]

    assert cal_calls == 1
    for mgr in (layer0.dcp_manager, layer1.dcp_manager):
        assert mgr.policy.calibrated
        assert mgr.policy.select_a2a_v_up_proj(4) == "latent_first"
        assert mgr.policy.select_a2a_v_up_proj(8) == "latent_first"
        assert mgr.policy.select_a2a_v_up_proj(16) == "v_first"
        assert mgr.policy.select_a2a_v_up_proj(32) == "v_first"


def _make_manager_vllm_config(
    *,
    dcp_comm_backend: str = "ag_rs",
    enable_jit_warmup: bool = False,
    kv_transfer_config: KVTransferConfig | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            num_ubatches=1,
            dcp_comm_backend=dcp_comm_backend,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=128,
            max_num_seqs=16,
        ),
        num_speculative_tokens=3,
        speculative_config=None,
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=128),
        kernel_config=SimpleNamespace(enable_jit_warmup=enable_jit_warmup),
        kv_transfer_config=kv_transfer_config,
    )


def test_mla_dcp_manager_widths_v_up_proj_and_jit_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    warmup_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        dcp._CORRECT_ATTN_CP_OUT_KERNEL,
        "register_warmup",
        lambda cfg, **kwargs: warmup_calls.append(kwargs),
    )

    # ag_rs + dcp_q_replicate=True + v_head_dim=256 < output_head_dim=512
    mgr_qrep = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(
            dcp_comm_backend="ag_rs", enable_jit_warmup=True
        ),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=256,
    )
    # Query gather width (8 * 576 = 4608) is omitted; LSE width (64, fp32) stays.
    assert mgr_qrep.dcp_all_gather_widths == ((64, torch.float32),)
    # Both L=512 (4096) and V=256 (2048) RS widths are registered.
    assert mgr_qrep.dcp_reduce_scatter_widths == (
        (4096, torch.bfloat16),
        (2048, torch.bfloat16),
    )
    assert isinstance(mgr_qrep.v_up_proj_combine, functools.partial)
    assert mgr_qrep.v_up_proj_combine.func is dcp.cp_lse_ag_out_rs_v_up_proj
    assert mgr_qrep.v_up_proj_combine.keywords["combine_fn"] is mgr_qrep.combine
    # JIT warmup registers both 512 and 256 head dims.
    assert [c["head_dim"] for c in warmup_calls] == [512, 256]

    # ag_rs + dcp_q_replicate=False keeps query width in AG widths.
    mgr_no_qrep = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=False,
        v_head_dim=256,
    )
    assert mgr_no_qrep.dcp_all_gather_widths == (
        (4608, torch.bfloat16),
        (64, torch.float32),
    )
    assert mgr_no_qrep.v_up_proj_combine is not None

    # Pure kv_producer disables ag_rs v_up_proj_combine (avoids 1.25 GiB W_UV_dcp).
    warmup_calls.clear()
    mgr_producer = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(
            dcp_comm_backend="ag_rs",
            enable_jit_warmup=True,
            kv_transfer_config=KVTransferConfig(
                kv_connector="NixlConnector", kv_role="kv_producer"
            ),
        ),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=False,
        v_head_dim=256,
    )
    assert mgr_producer.v_up_proj_combine is None
    assert mgr_producer.dcp_reduce_scatter_widths == ((4096, torch.bfloat16),)
    assert [c["head_dim"] for c in warmup_calls] == [512]

    # kv_consumer and kv_both keep ag_rs v_up_proj_combine enabled.
    for role in ("kv_consumer", "kv_both"):
        mgr_role = dcp.MLADCPManager(
            vllm_config=_make_manager_vllm_config(
                dcp_comm_backend="ag_rs",
                kv_transfer_config=KVTransferConfig(
                    kv_connector="NixlConnector", kv_role=role
                ),
            ),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            num_heads=8,
            query_head_dim=576,
            output_head_dim=512,
            query_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            padded_num_heads=None,
            is_lse_base_on_e=False,
            use_pcp=False,
            dcp_q_replicate=True,
            v_head_dim=256,
        )
        assert isinstance(mgr_role.v_up_proj_combine, functools.partial)
        assert mgr_role.v_up_proj_combine.func is dcp.cp_lse_ag_out_rs_v_up_proj

    # a2a keeps dcp_a2a_v_up_proj_lse_reduce untouched and omits AG/RS widths.
    mgr_a2a = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="a2a"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=256,
    )
    assert isinstance(mgr_a2a.v_up_proj_combine, functools.partial)
    assert mgr_a2a.v_up_proj_combine.func is dcp.dcp_a2a_v_up_proj_lse_reduce
    assert mgr_a2a.dcp_all_gather_widths == ()
    assert mgr_a2a.dcp_reduce_scatter_widths == ()


def test_pcie_ipc_reduce_scatter_multi_width_2048_and_4096(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)

    mgr = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=256,
    )

    class _FakeLayer(torch.nn.Module):
        dcp_manager = mgr

    discovered_rs = pcie_ipc.dcp_reduce_scatter_widths([_FakeLayer()], torch.bfloat16)
    discovered_ag = pcie_ipc.all_gather_widths(
        [_FakeLayer()], torch.bfloat16, include_dcp=True
    )
    assert discovered_rs == {2048, 4096}
    # LSE width (64 * fp32 = 128 * bf16); query width 4608 omitted.
    assert discovered_ag == {128}

    rs_ws = Mock()
    rs_ws.supports.return_value = True
    rs_factory = Mock(return_value=rs_ws)
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(
            PcieIpcAllReduceWorkspace=Mock(return_value=Mock()),
            PcieIpcReduceScatterWorkspace=rs_factory,
            PcieIpcAllGatherWorkspace=Mock(return_value=Mock()),
        ),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    ar = pcie_ipc.FlashInferPcieIpcAllReduce.__new__(
        pcie_ipc.FlashInferPcieIpcAllReduce
    )
    ar.__dict__.update(
        disabled=False,
        group=object(),
        tune_group=object(),
        device=torch.device("cuda:0"),
        world_size=8,
        rank=0,
        workspace=None,
        ag_rs_requested=True,
        ag_workspace=None,
        rs_workspace=None,
        hidden_dim=0,
        widths=frozenset(),
        ar_envelope={},
        ar_max_rows={},
        sp_ag_envelope=None,
        sp_ag_max_rows=0,
        rs_widths=frozenset(),
        rs_envelope={},
        rs_max_rows={},
        dtype=None,
    )
    ar.setup(
        hidden_dim=6144,
        dtype=torch.bfloat16,
        capture_sizes=[8, 16, 64, 80, 128, 256, 512],
        tune_cache=tmp_path / "pcie_ipc_allreduce_tp8.json",
        rs_widths=discovered_rs,
    )
    # Without pynccl calibration, pure 2 MiB VRAM safety cap sizes each width.
    assert ar.rs_max_rows == {2048: 512, 4096: 256, 6144: 64}
    assert rs_factory.call_args.kwargs["max_numel"] == 512 * 2048
    rs_ws.tune.assert_called_once()
    assert rs_ws.tune.call_args.args[0] == [2048, 4096, 6144]

    # Calibrated per-width envelopes govern runtime admission.
    ar.rs_envelope = {
        2048: EnvelopeDecision.from_points([(1, True), (128, True), (160, False)]),
        4096: EnvelopeDecision.from_points([(1, True), (64, True), (80, False)]),
        6144: EnvelopeDecision.from_points([(1, True), (42, True), (64, False)]),
    }
    ar.rs_max_rows = {w: dec.max_winning_rows for w, dec in ar.rs_envelope.items()}

    def _fake_cuda_2d(rows: int, cols: int) -> SimpleNamespace:
        return SimpleNamespace(
            is_cuda=True,
            is_contiguous=lambda: True,
            dim=lambda: 2,
            shape=(rows, cols),
            dtype=torch.bfloat16,
            device=torch.device("cuda:0"),
            numel=lambda: rows * cols,
            element_size=lambda: 2,
            data_ptr=lambda: 256,
        )

    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 80, 2048))
    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 128, 2048))
    assert not ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 129, 2048))
    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 64, 4096))
    assert not ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 80, 4096))


@pytest.mark.parametrize(
    ("cls", "cfg_qrep", "env_qrep", "dcp_size", "pcp_size", "expected_qrep"),
    [
        (DeepseekV32Attention, True, None, 8, 1, True),
        (DeepseekV32Attention, False, None, 8, 1, False),
        (DeepseekV32Attention, False, True, 8, 1, True),
        (DeepseekV32Attention, True, False, 8, 1, False),
        (DeepseekV32Attention, True, None, 1, 1, False),
        (DeepseekV32Attention, True, None, 8, 2, False),
        (DeepseekV32MLAAttention, True, None, 8, 1, False),
    ],
)
def test_deepseek_v32_attention_init_qrep_selection(
    monkeypatch: pytest.MonkeyPatch,
    cls: type[DeepseekV32Attention],
    cfg_qrep: bool,
    env_qrep: bool | None,
    dcp_size: int,
    pcp_size: int,
    expected_qrep: bool,
) -> None:
    from vllm.model_executor.layers import linear as linear_mod
    from vllm.model_executor.layers.attention import mla_attention as mla_mod
    from vllm.models.deepseek_v32.amd import rocm as rocm_mod

    vllm_config = SimpleNamespace(
        quant_config=None,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            decode_context_parallel_size=dcp_size,
            prefill_context_parallel_size=pcp_size,
            dcp_q_replicate=cfg_qrep,
            use_sequence_parallel_moe=False,
        ),
        model_config=SimpleNamespace(max_model_len=1024),
    )
    hf_config = SimpleNamespace(
        hidden_size=64,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=16,
        kv_lora_rank=16,
        num_attention_heads=16,
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default"},
        index_topk=4,
        index_n_heads=2,
        index_head_dim=8,
        num_hidden_layers=2,
    )

    monkeypatch.setattr(v32_attn_mod, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(linear_mod, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(linear_mod, "get_tensor_model_parallel_rank", lambda: 3)
    monkeypatch.setattr(linear_mod, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(v32_attn_mod, "compute_skip_topk_layers", lambda _cfg: {0})
    monkeypatch.setattr(v32_attn_mod, "get_rope", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(
        v32_attn_mod,
        "DeepSeekV2FusedQkvAProjLinear",
        lambda *a, **k: torch.nn.Identity(),
    )
    monkeypatch.setattr(v32_attn_mod, "RMSNorm", lambda *a, **k: torch.nn.Identity())
    monkeypatch.setattr(
        v32_attn_mod, "RowParallelLinear", lambda *a, **k: torch.nn.Identity()
    )
    monkeypatch.setattr(
        v32_attn_mod,
        "ColumnParallelLinear",
        type(
            "_StubColLinear",
            (ColumnParallelLinear,),
            {
                "__init__": lambda self, *a, **k: torch.nn.Module.__init__(self),
            },
        ),
    )

    class _StubDCPColLinear(DCPGroupColumnParallelLinear):
        def __init__(self, *args, **kwargs):
            torch.nn.Module.__init__(self)
            self.group_size = max(dcp_size, 1)
            self.qrep_active = self.group_size > 1
            self.rank_in_group = 3 % self.group_size

    monkeypatch.setattr(v32_attn_mod, "DCPGroupColumnParallelLinear", _StubDCPColLinear)
    monkeypatch.setattr(
        rocm_mod, "ROCMAiterMLASparseBackend", SimpleNamespace(get_name=lambda: "ROCM")
    )

    seen_super_kwargs: dict[str, Any] = {}

    def _fake_mla_init(self, **kwargs):
        torch.nn.Module.__init__(self)
        seen_super_kwargs.update(kwargs)
        self.dcp_q_replicate = kwargs.get("dcp_q_replicate", False)
        self.use_pcp = pcp_size > 1
        self.layer_name = kwargs["prefix"]
        self.kv_cache_dtype = "auto"
        self.impl = SimpleNamespace(supports_quant_query_input=False)
        self.hisparse_cache = None
        self.attn_backend = SimpleNamespace(
            uses_standard_mla_cache_layout=lambda _dt: True
        )

    monkeypatch.setattr(mla_mod.MLAAttention, "__init__", _fake_mla_init)

    if env_qrep is None:
        monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    else:
        monkeypatch.setenv("VLLM_DCP_Q_REPLICATE", "1" if env_qrep else "0")

    layer = cls(vllm_config, hf_config, prefix="model.layers.0.self_attn")
    assert seen_super_kwargs["dcp_q_replicate"] is expected_qrep
    assert layer.dcp_q_replicate is expected_qrep
    assert isinstance(layer.q_b_proj, _StubDCPColLinear) is expected_qrep


def test_deepseek_v32_attention_qrep_forward_and_v_up_proj_combine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dcp_world_size = 4
    rank_in_group = 1
    num_local_heads = 2
    q_heads = num_local_heads * dcp_world_size
    qk_nope_dim = 4
    qk_rope_dim = 2
    qk_head_dim = qk_nope_dim + qk_rope_dim
    kv_lora_rank = 8
    v_head_dim = 4
    q_lora_rank = 6
    num_tokens = 3

    attn = DeepseekV32Attention.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.W_UK_T_mxfp8 = None
    attn.W_UK_T_dcp_qrep_mxfp8 = None
    attn.W_UV_mxfp8 = None
    attn.W_UV_dcp_mxfp8 = None
    attn.layer_name = "layer0.self_attn.attn"
    attn.num_heads = num_local_heads
    attn.num_local_heads = num_local_heads
    attn.qk_nope_head_dim = qk_nope_dim
    attn.qk_rope_head_dim = qk_rope_dim
    attn.qk_head_dim = qk_head_dim
    attn.q_lora_rank = q_lora_rank
    attn.kv_lora_rank = kv_lora_rank
    attn.v_head_dim = v_head_dim
    attn.use_pcp = False
    attn.pcp_shard_decode_requests = False
    attn.dcp_q_replicate = True
    attn.sequence_parallel_moe = False
    attn.skip_topk = True
    attn.indexer = None
    attn.topk_indices_buffer = torch.full((16, 4), -1, dtype=torch.int32)
    attn.kv_cache_dtype = "fp8_ds_mla"
    attn._k_scale = torch.ones(1)
    attn._k_scale_float = 1.0
    attn._q_scale = torch.ones(1)
    attn._fp8_query = False
    attn._fp8_kv_needs_view = False
    attn._fuse_mla_cache_write = True
    attn._index_rope_interleave = False
    attn._dense_mha_metadata_layer_name = ""
    attn.kv_cache = torch.empty(0)
    attn.kv_b_proj = SimpleNamespace()  # type: ignore[assignment]
    attn.q_a_layernorm = SimpleNamespace(
        weight=torch.ones(q_lora_rank), variance_epsilon=1e-6
    )  # type: ignore[assignment]
    attn.kv_a_layernorm = SimpleNamespace(
        weight=torch.ones(kv_lora_rank), variance_epsilon=1e-6
    )  # type: ignore[assignment]
    attn.rotary_emb = Mock(
        side_effect=lambda _pos, x: (x + 10.0, None),
        cos_sin_cache=torch.ones(16, qk_rope_dim),
    )

    class _FakeQProj(torch.nn.Module):
        group_size = dcp_world_size
        qrep_active = True

        def __call__(self, q_c: torch.Tensor):
            return (
                torch.arange(
                    q_c.shape[0] * q_heads * qk_head_dim, dtype=q_c.dtype
                ).view(q_c.shape[0], q_heads * qk_head_dim)
                * 0.01,
                None,
            )

        def _local_view(self, out: torch.Tensor) -> torch.Tensor:
            n = out.shape[-2] // self.group_size
            start = rank_in_group * n
            return out[..., start : start + n, :].contiguous()

    attn.q_b_proj = _FakeQProj()  # type: ignore[assignment]
    attn.fused_qkv_a_proj = lambda h: (
        torch.ones(h.shape[0], q_lora_rank + kv_lora_rank + qk_rope_dim),
        None,
    )  # type: ignore[assignment]
    attn.o_proj = lambda x: (x, None)  # type: ignore[assignment]

    # Distinct sentinel weights to prove W_UK_T_dcp_qrep is used (not W_UK_T)
    # and W_UV_dcp via v_up_proj_combine skips the redundant W_UV BMM.
    attn.register_parameter(
        "W_UK_T",
        torch.nn.Parameter(
            torch.full((num_local_heads, qk_nope_dim, kv_lora_rank), 999.0),
            requires_grad=False,
        ),
    )
    attn.register_parameter(
        "W_UK_T_dcp_qrep",
        torch.nn.Parameter(
            torch.ones(q_heads, qk_nope_dim, kv_lora_rank),
            requires_grad=False,
        ),
    )
    attn.register_parameter(
        "W_UV",
        torch.nn.Parameter(
            torch.full((num_local_heads, kv_lora_rank, v_head_dim), -777.0),
            requires_grad=False,
        ),
    )
    attn.register_parameter(
        "W_UV_dcp",
        torch.nn.Parameter(
            torch.ones(q_heads, kv_lora_rank, v_head_dim),
            requires_grad=False,
        ),
    )

    recorded: dict[str, Any] = {
        "fused_q_shapes": [],
        "query_gather_calls": 0,
        "forward_mqa_inputs": [],
        "forward_mqa_dcp_gathered_calls": 0,
        "combine_calls": 0,
        "v_up_proj_combine_calls": [],
    }

    class _StubImpl:
        def __init__(self) -> None:
            self.dcp_world_size = dcp_world_size
            self.pcp_world_size = 1

        def prepare_for_batch(self, _meta):
            return None

        def record_logical_topk_ready(self):
            return None

        def forward_mqa(self, q, kv_cache, metadata, layer):
            # Must receive a single tensor (not tuple) with all q_heads.
            assert isinstance(q, torch.Tensor)
            recorded["forward_mqa_inputs"].append(tuple(q.shape))
            out = torch.full((q.shape[0], q.shape[1], kv_lora_rank), 2.0)
            lse = torch.zeros((q.shape[0], q.shape[1]))
            return out, lse

        def forward_mqa_dcp_gathered(self, *args, **kwargs):
            recorded["forward_mqa_dcp_gathered_calls"] += 1
            raise AssertionError(
                "dcp_gather must be disabled when dcp_q_replicate=True"
            )

    attn.impl = _StubImpl()  # type: ignore[assignment]

    def _query_gather(_q):
        recorded["query_gather_calls"] += 1
        raise AssertionError("query_gather must be skipped when dcp_q_replicate=True")

    def _combine(out, lse, *, seq_lens=None, query_start_loc=None):
        recorded["combine_calls"] += 1
        return out[:, :num_local_heads, :]

    def _v_up_proj_combine(out, lse, w_uv, dst, *, seq_lens=None, query_start_loc=None):
        recorded["v_up_proj_combine_calls"].append(
            (
                tuple(out.shape),
                tuple(lse.shape),
                w_uv is attn.W_UV_dcp,
                tuple(dst.shape),
            )
        )
        dst.fill_(42.0)

    attn.dcp_manager = SimpleNamespace(
        group=SimpleNamespace(rank_in_group=rank_in_group),
        query_gather=_query_gather,
        combine=_combine,
        v_up_proj_combine=_v_up_proj_combine,
    )  # type: ignore[assignment]

    gather_stub = DCPPrefillGather(
        workspace_starts=torch.tensor([0], dtype=torch.int32),
        local_blocks=torch.zeros(4, dtype=torch.int32),
        local_offsets=torch.arange(4, dtype=torch.int32),
        num_rows=4,
        shard_rows=4,
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
        shardq=None,
        dcp_prefill_gather=gather_stub,
        prefill=None,
    )
    fwd_ctx = SimpleNamespace(
        slot_mapping={},
        attn_metadata={attn.layer_name: attn_metadata},
        cudagraph_runtime_mode=None,
    )
    monkeypatch.setattr(v32_attn_mod, "get_forward_context", lambda: fwd_ctx)
    monkeypatch.setattr(
        v32_attn_mod,
        "get_attention_context",
        lambda _name: (attn_metadata, attn, torch.empty(0), None),
    )
    monkeypatch.setattr(
        v32_attn_mod,
        "fused_norm_rope",
        lambda pos, q_c, *a, **k: q_c,
    )

    def _fake_fused_q(
        pos, q_pe, cos_sin, idx_q, idx_cs, ql_nope, *a, q_pe_out=None, **k
    ):
        recorded["fused_q_shapes"].append((tuple(q_pe.shape), tuple(ql_nope.shape)))
        if q_pe_out is not None:
            q_pe_out.copy_(q_pe + 1.0)
            return None, None, q_pe_out
        return None, None, q_pe + 1.0

    monkeypatch.setattr(v32_attn_mod, "fused_q", _fake_fused_q)

    @contextmanager
    def _noop_slot(*_a, **_k):
        yield

    monkeypatch.setattr(v32_attn_mod, "dbo_handoff_slot", _noop_slot)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    out = attn.forward(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.ones((num_tokens, 16)),
    )
    assert recorded["fused_q_shapes"] == [
        ((num_tokens, q_heads, qk_rope_dim), (num_tokens, q_heads, kv_lora_rank))
    ]
    assert recorded["query_gather_calls"] == 0
    assert recorded["forward_mqa_dcp_gathered_calls"] == 0
    assert recorded["forward_mqa_inputs"] == [
        (num_tokens, q_heads, kv_lora_rank + qk_rope_dim)
    ]
    assert recorded["combine_calls"] == 0
    assert recorded["v_up_proj_combine_calls"] == [
        (
            (num_tokens, q_heads, kv_lora_rank),
            (num_tokens, q_heads),
            True,
            (num_tokens, num_local_heads * v_head_dim),
        )
    ]
    # Output came from v_up_proj_combine (42.0), NOT from W_UV (-777.0).
    assert torch.all(out == 42.0)

    # With LoRA attached to kv_b_proj, falls back to combine + W_UV BMM.
    attn.kv_b_proj = SimpleNamespace(apply_mla_absorbed_kv_b_lora=lambda *a, **k: None)  # type: ignore[assignment]
    out_lora = attn.forward(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.ones((num_tokens, 16)),
    )
    assert recorded["combine_calls"] == 1
    assert torch.all(out_lora == 2.0 * kv_lora_rank * (-777.0))


@pytest.mark.parametrize("fp8_mqa_q", [False, True])
def test_deepseek_v32_attention_qrep_mha_prefill_uses_local_view(
    monkeypatch: pytest.MonkeyPatch,
    fp8_mqa_q: bool,
) -> None:
    dcp_world_size = 4
    rank_in_group = 2
    num_local_heads = 2
    q_heads = num_local_heads * dcp_world_size
    qk_nope_dim = 4
    qk_rope_dim = 2
    num_tokens = 3

    attn = DeepseekV32Attention.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.layer_name = "layer0.self_attn.attn"
    attn.num_local_heads = num_local_heads
    attn.qk_nope_head_dim = qk_nope_dim
    attn.qk_rope_head_dim = qk_rope_dim
    attn.use_pcp = False
    attn.dcp_q_replicate = True
    attn.indexer = None
    attn.skip_topk = True
    attn.impl = SimpleNamespace(
        dcp_world_size=dcp_world_size,
        record_logical_topk_ready=lambda: None,
        prepare_for_batch=lambda _m: None,
    )  # type: ignore[assignment]
    attn.rotary_emb = lambda _pos, x: (x + 100.0, None)  # type: ignore[assignment]

    class _LocalViewProj:
        group_size = dcp_world_size

        def _local_view(self, t: torch.Tensor) -> torch.Tensor:
            n = t.shape[-2] // self.group_size
            start = rank_in_group * n
            return t[..., start : start + n, :].contiguous()

    attn.q_b_proj = _LocalViewProj()  # type: ignore[assignment]

    captured_mha_q: list[torch.Tensor] = []
    attn.forward_impl = (  # type: ignore[assignment]
        lambda mha_q, *a, **k: captured_mha_q.append(mha_q)
    )
    monkeypatch.setattr(attn, "_use_sparse_mha", lambda _m: True)
    attn_metadata = SimpleNamespace(num_actual_tokens=num_tokens)
    monkeypatch.setattr(
        v32_attn_mod,
        "get_attention_context",
        lambda _name: (attn_metadata, attn, torch.empty(0), None),
    )

    q_nope = torch.arange(
        num_tokens * q_heads * qk_nope_dim, dtype=torch.bfloat16
    ).view(num_tokens, q_heads, qk_nope_dim)
    q_pe = (
        torch.arange(num_tokens * q_heads * qk_rope_dim, dtype=torch.bfloat16).view(
            num_tokens, q_heads, qk_rope_dim
        )
        + 1000
    )
    mqa_q = (
        torch.zeros(num_tokens, q_heads, 10, dtype=torch.float8_e4m3fn)
        if fp8_mqa_q
        else q_pe + 5.0
    )
    attn._sparse_indexer_and_attn(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.empty(num_tokens, 4),
        q_nope,
        q_pe,
        None,
        None,
        None,
        torch.empty(num_tokens, 8),
        torch.empty(num_tokens, qk_rope_dim),
        torch.empty(num_tokens, q_heads, 8),
        mqa_q,
        torch.empty(num_tokens, num_local_heads * 4),
        attn.layer_name,
    )

    assert len(captured_mha_q) == 1
    actual_mha_q = captured_mha_q[0]
    assert actual_mha_q.shape == (
        num_tokens,
        num_local_heads,
        qk_nope_dim + qk_rope_dim,
    )
    local_slice = slice(
        rank_in_group * num_local_heads, (rank_in_group + 1) * num_local_heads
    )
    expected_nope = q_nope[:, local_slice, :]
    expected_pe = (
        (q_pe[:, local_slice, :] + 100.0)
        if fp8_mqa_q
        else (q_pe[:, local_slice, :] + 5.0)
    )
    torch.testing.assert_close(
        actual_mha_q, torch.cat((expected_nope, expected_pe), dim=-1)
    )


@pytest.mark.parametrize("mode", ["dcp_qrep", "dcp_query_gather", "single_rank"])
def test_deepseek_v32_bf16_mqa_q_zero_copy_layout(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """BF16 MQA pre-allocates [T, H, L + R], runs bmm(out=) + fused_q(q_pe_out=),
    and passes a single contiguous tensor downstream with zero torch.cat calls."""
    dcp_world_size = 1 if mode == "single_rank" else 4
    dcp_q_replicate = mode == "dcp_qrep"
    num_local_heads = 2
    q_heads = num_local_heads * dcp_world_size if dcp_q_replicate else num_local_heads
    qk_nope_dim = 4
    qk_rope_dim = 2
    qk_head_dim = qk_nope_dim + qk_rope_dim
    kv_lora_rank = 8
    v_head_dim = 4
    q_lora_rank = 6
    num_tokens = 3

    gen = torch.Generator().manual_seed(172)
    q_proj_out = torch.randn(
        (num_tokens, q_heads * qk_head_dim), generator=gen, dtype=torch.bfloat16
    )
    w_uk_t = torch.randn(
        (q_heads, qk_nope_dim, kv_lora_rank), generator=gen, dtype=torch.bfloat16
    )

    attn = DeepseekV32Attention.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.W_UK_T_mxfp8 = None
    attn.W_UK_T_dcp_qrep_mxfp8 = None
    attn.W_UV_mxfp8 = None
    attn.W_UV_dcp_mxfp8 = None
    attn.layer_name = "layer0.self_attn.attn"
    attn.num_heads = num_local_heads
    attn.num_local_heads = num_local_heads
    attn.qk_nope_head_dim = qk_nope_dim
    attn.qk_rope_head_dim = qk_rope_dim
    attn.qk_head_dim = qk_head_dim
    attn.q_lora_rank = q_lora_rank
    attn.kv_lora_rank = kv_lora_rank
    attn.v_head_dim = v_head_dim
    attn.use_pcp = False
    attn.pcp_shard_decode_requests = False
    attn.dcp_q_replicate = dcp_q_replicate
    attn.sequence_parallel_moe = False
    attn.skip_topk = True
    attn.indexer = None
    attn.topk_indices_buffer = torch.full((16, 4), -1, dtype=torch.int32)
    attn.kv_cache_dtype = "auto"
    attn._k_scale = torch.ones(1)
    attn._k_scale_float = 1.0
    attn._q_scale = torch.ones(1)
    attn._fp8_query = False
    attn._fp8_kv_needs_view = False
    attn._fuse_mla_cache_write = True
    attn._index_rope_interleave = False
    attn._dense_mha_metadata_layer_name = ""
    attn.kv_cache = torch.empty(0)
    attn.kv_b_proj = SimpleNamespace()  # type: ignore[assignment]
    attn.q_a_layernorm = SimpleNamespace(
        weight=torch.ones(q_lora_rank, dtype=torch.bfloat16), variance_epsilon=1e-6
    )  # type: ignore[assignment]
    attn.kv_a_layernorm = SimpleNamespace(
        weight=torch.ones(kv_lora_rank, dtype=torch.bfloat16), variance_epsilon=1e-6
    )  # type: ignore[assignment]
    attn.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.ones((16, qk_rope_dim), dtype=torch.float32)
    )  # type: ignore[assignment]
    attn.fused_qkv_a_proj = lambda x: (  # type: ignore[assignment]
        torch.ones(
            (x.shape[0], q_lora_rank + kv_lora_rank + qk_rope_dim),
            dtype=torch.bfloat16,
        ),
        None,
    )

    class _StubQProj:
        group_size = dcp_world_size

        def __call__(self, _q_c: torch.Tensor):
            return q_proj_out, None

    attn.q_b_proj = _StubQProj()  # type: ignore[assignment]
    attn.W_UK_T = None if dcp_q_replicate else w_uk_t
    attn.W_UK_T_dcp_qrep = w_uk_t if dcp_q_replicate else None
    attn.W_UV = torch.ones(
        (num_local_heads, kv_lora_rank, v_head_dim), dtype=torch.bfloat16
    )
    attn.W_UV_dcp = None
    attn.o_proj = lambda x: (x, None)  # type: ignore[assignment]

    captured: dict[str, Any] = {}

    class _StubImpl:
        dcp_world_size = 1 if mode == "single_rank" else 4
        pcp_world_size = 1
        dcp_kv_cache_interleave_size = 1
        dcp_lse_base_on_e = False

        def record_logical_topk_ready(self) -> None:
            pass

        def prepare_for_batch(self, _metadata: Any) -> None:
            pass

        def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
            del kv_c_and_k_pe_cache, attn_metadata, layer
            captured["mqa_q"] = q
            heads = q.shape[1]
            return (
                torch.zeros((q.shape[0], heads, kv_lora_rank), dtype=q.dtype),
                torch.zeros((q.shape[0], heads), dtype=torch.float32),
            )

    attn.impl = _StubImpl()  # type: ignore[assignment]

    if dcp_world_size > 1:

        def _query_gather(q: torch.Tensor) -> torch.Tensor:
            captured["query_gather_q"] = q
            return q.repeat(1, dcp_world_size, 1)

        attn.dcp_manager = SimpleNamespace(
            group=SimpleNamespace(rank_in_group=0),
            query_gather=_query_gather,
            combine=lambda out, _lse, **_k: out[:, :num_local_heads, :],
            v_up_proj_combine=None,
        )  # type: ignore[assignment]
    else:
        attn.dcp_manager = None

    attn_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
        shardq=None,
        dcp_prefill_gather=None,
        prefill=None,
    )
    fwd_ctx = SimpleNamespace(
        slot_mapping={},
        attn_metadata={attn.layer_name: attn_metadata},
        cudagraph_runtime_mode=None,
    )
    monkeypatch.setattr(v32_attn_mod, "get_forward_context", lambda: fwd_ctx)
    monkeypatch.setattr(
        v32_attn_mod,
        "get_attention_context",
        lambda _name: (attn_metadata, attn, torch.empty(0), None),
    )
    monkeypatch.setattr(v32_attn_mod, "fused_norm_rope", lambda pos, q_c, *a, **k: q_c)

    def _fake_fused_q(
        pos, q_pe, cos_sin, idx_q, idx_cs, ql_nope, *a, q_pe_out=None, **k
    ):
        captured["q_pe_out"] = q_pe_out
        captured["ql_nope"] = ql_nope
        assert q_pe_out is not None
        q_pe_out.copy_(q_pe + 1.0)
        return None, None, q_pe_out

    monkeypatch.setattr(v32_attn_mod, "fused_q", _fake_fused_q)

    @contextmanager
    def _noop_slot(*_a, **_k):
        yield

    monkeypatch.setattr(v32_attn_mod, "dbo_handoff_slot", _noop_slot)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    orig_cat = torch.cat
    cat_calls = 0

    def _spy_cat(*args, **kwargs):
        nonlocal cat_calls
        cat_calls += 1
        return orig_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", _spy_cat)

    attn.forward(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.ones((num_tokens, 16), dtype=torch.bfloat16),
    )

    assert cat_calls == 0
    q_pe_out = captured["q_pe_out"]
    ql_nope = captured["ql_nope"]
    packed_stride = kv_lora_rank + qk_rope_dim
    assert q_pe_out.stride() == (q_heads * packed_stride, packed_stride, 1)
    assert ql_nope.untyped_storage().data_ptr() == q_pe_out.untyped_storage().data_ptr()

    q_nope_ref, q_pe_ref = q_proj_out.view(num_tokens, q_heads, qk_head_dim).split(
        [qk_nope_dim, qk_rope_dim], dim=-1
    )
    expected_mqa_q = orig_cat(
        [
            torch.bmm(q_nope_ref.transpose(0, 1), w_uk_t).transpose(0, 1),
            q_pe_ref + 1.0,
        ],
        dim=-1,
    )

    actual_packed = (
        captured["query_gather_q"] if mode == "dcp_query_gather" else captured["mqa_q"]
    )
    assert isinstance(actual_packed, torch.Tensor)
    assert actual_packed.is_contiguous()
    assert torch.equal(actual_packed, expected_mqa_q)


@pytest.mark.parametrize("dcp_q_replicate", [False, True])
def test_deepseek_v32_mha_prefill_accepts_packed_bf16_mqa_q(
    monkeypatch: pytest.MonkeyPatch,
    dcp_q_replicate: bool,
) -> None:
    """MHA prefill extracts the RoPE tail from a packed [T, H, L + R] BF16 mqa_q."""
    dcp_world_size = 4
    rank_in_group = 1
    num_local_heads = 2
    q_heads = num_local_heads * dcp_world_size if dcp_q_replicate else num_local_heads
    qk_nope_dim = 4
    qk_rope_dim = 2
    kv_lora_rank = 8
    num_tokens = 3

    attn = DeepseekV32Attention.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.layer_name = "layer0.self_attn.attn"
    attn.num_local_heads = num_local_heads
    attn.qk_nope_head_dim = qk_nope_dim
    attn.qk_rope_head_dim = qk_rope_dim
    attn.kv_lora_rank = kv_lora_rank
    attn.use_pcp = False
    attn.dcp_q_replicate = dcp_q_replicate
    attn.indexer = None
    attn.skip_topk = True
    attn.impl = SimpleNamespace(
        dcp_world_size=dcp_world_size,
        record_logical_topk_ready=lambda: None,
        prepare_for_batch=lambda _m: None,
    )  # type: ignore[assignment]

    if dcp_q_replicate:

        class _LocalViewProj:
            group_size = dcp_world_size

            def _local_view(self, t: torch.Tensor) -> torch.Tensor:
                n = t.shape[-2] // self.group_size
                start = rank_in_group * n
                return t[..., start : start + n, :].contiguous()

        attn.q_b_proj = _LocalViewProj()  # type: ignore[assignment]

    captured_mha_q: list[torch.Tensor] = []
    attn.forward_impl = (  # type: ignore[assignment]
        lambda mha_q, *a, **k: captured_mha_q.append(mha_q)
    )
    monkeypatch.setattr(attn, "_use_sparse_mha", lambda _m: True)
    attn_metadata = SimpleNamespace(num_actual_tokens=num_tokens)
    monkeypatch.setattr(
        v32_attn_mod,
        "get_attention_context",
        lambda _name: (attn_metadata, attn, torch.empty(0), None),
    )

    q_nope = torch.arange(
        num_tokens * q_heads * qk_nope_dim, dtype=torch.bfloat16
    ).view(num_tokens, q_heads, qk_nope_dim)
    q_pe = (
        torch.arange(num_tokens * q_heads * qk_rope_dim, dtype=torch.bfloat16).view(
            num_tokens, q_heads, qk_rope_dim
        )
        + 500
    )
    packed_mqa_q = torch.empty(
        (num_tokens, q_heads, kv_lora_rank + qk_rope_dim), dtype=torch.bfloat16
    )
    packed_mqa_q[..., :kv_lora_rank].fill_(-99.0)
    packed_mqa_q[..., kv_lora_rank:].copy_(q_pe + 7.0)

    attn._sparse_indexer_and_attn(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.empty(num_tokens, 4),
        q_nope,
        q_pe,
        None,
        None,
        None,
        torch.empty(num_tokens, kv_lora_rank),
        torch.empty(num_tokens, qk_rope_dim),
        packed_mqa_q[..., :kv_lora_rank],
        packed_mqa_q,
        torch.empty(num_tokens, num_local_heads * 4),
        attn.layer_name,
    )

    assert len(captured_mha_q) == 1
    if dcp_q_replicate:
        sl = slice(
            rank_in_group * num_local_heads, (rank_in_group + 1) * num_local_heads
        )
        expected = torch.cat((q_nope[:, sl, :], q_pe[:, sl, :] + 7.0), dim=-1)
    else:
        expected = torch.cat((q_nope, q_pe + 7.0), dim=-1)
    assert torch.equal(captured_mha_q[0], expected)


def test_is_fused_q_cutedsl_supported_strided_q_pe_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CuTeDSL support check accepts 16-elem/32B-aligned strided q_pe_out slices
    and rejects misaligned or mismatched outputs."""
    pytest.importorskip("cutlass")
    from vllm.models.deepseek_v32.nvidia.ops import fused_q_cutedsl as fq_dsl

    monkeypatch.setattr(
        fq_dsl.current_platform, "has_device_capability", lambda cap: cap == 100
    )
    t, h, nope_dim, rope_dim = 4, 8, 512, 64
    q_pe = torch.empty((t, h, rope_dim), dtype=torch.bfloat16)
    ql_nope = torch.empty((t, h, nope_dim), dtype=torch.bfloat16)

    # Contiguous [T, H, 576] tail slice [..., 512:] satisfies stride % 16 == 0
    # and 32-byte alignment (512 * 2B = 1024B).
    packed = torch.empty((t, h, nope_dim + rope_dim), dtype=torch.bfloat16)
    assert packed.data_ptr() % 32 == 0
    strided_tail = packed[..., nope_dim:]
    assert fq_dsl.is_fused_q_cutedsl_supported(
        q_pe,
        ql_nope,
        None,
        has_indexer=False,
        quantize_mqa=False,
        q_pe_out=strided_tail,
    )

    # Non-multiple-of-16 head stride must fall back to Triton.
    odd_packed = torch.empty((t, h, nope_dim + rope_dim + 2), dtype=torch.bfloat16)
    assert not fq_dsl.is_fused_q_cutedsl_supported(
        q_pe,
        ql_nope,
        None,
        has_indexer=False,
        quantize_mqa=False,
        q_pe_out=odd_packed[..., :rope_dim],
    )

    # Misaligned base pointer (2B offset -> data_ptr % 32 != 0) must fall back.
    raw = torch.empty(t * h * (nope_dim + rope_dim) + 16, dtype=torch.bfloat16)
    misaligned = torch.as_strided(
        raw[1:],
        size=(t, h, rope_dim),
        stride=(h * (nope_dim + rope_dim), nope_dim + rope_dim, 1),
    )
    assert misaligned.data_ptr() % 32 != 0
    assert not fq_dsl.is_fused_q_cutedsl_supported(
        q_pe,
        ql_nope,
        None,
        has_indexer=False,
        quantize_mqa=False,
        q_pe_out=misaligned,
    )

    # Wrong dtype or shape must fall back.
    assert not fq_dsl.is_fused_q_cutedsl_supported(
        q_pe,
        ql_nope,
        None,
        has_indexer=False,
        quantize_mqa=False,
        q_pe_out=strided_tail.float(),
    )
    assert not fq_dsl.is_fused_q_cutedsl_supported(
        q_pe,
        ql_nope,
        None,
        has_indexer=False,
        quantize_mqa=False,
        q_pe_out=torch.empty((t + 1, h, rope_dim), dtype=torch.bfloat16),
    )


def test_fused_q_passes_strided_q_pe_out_to_kernel_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fused_q` validates `q_pe_out` and passes its actual strides to the kernel."""
    from vllm.models.deepseek_v32.common import kernels as dsv32_kernels

    monkeypatch.setattr(dsv32_kernels.current_platform, "is_cuda", lambda: False)
    captured_args: dict[str, Any] = {}

    class _FakeTritonKernel:
        def __getitem__(self, grid):
            captured_args["grid"] = grid

            def _launch(*args, **kwargs):
                captured_args["args"] = args
                captured_args["kwargs"] = kwargs

            return _launch

    monkeypatch.setattr(dsv32_kernels, "_fused_q_kernel", _FakeTritonKernel())

    t, h, nope_dim, rope_dim = 3, 4, 16, 4
    pos = torch.arange(t, dtype=torch.int64)
    q_pe = torch.randn((t, h, rope_dim), dtype=torch.bfloat16)
    cos_sin = torch.ones((16, rope_dim), dtype=torch.float32)
    q_scale = torch.ones(1, dtype=torch.float32)
    packed = torch.empty((t, h, nope_dim + rope_dim), dtype=torch.bfloat16)
    ql_nope = packed[..., :nope_dim]
    q_pe_out = packed[..., nope_dim:]

    _, _, out = dsv32_kernels.fused_q(
        pos,
        q_pe,
        cos_sin,
        None,
        None,
        ql_nope,
        q_scale,
        None,
        0.0,
        0.0,
        has_indexer=False,
        quantize_mqa=False,
        q_pe_out=q_pe_out,
    )
    assert out is q_pe_out
    # Kernel receives q_pe_out and its exact non-contiguous (H*(L+R), L+R) strides.
    k_args = captured_args["args"]
    assert k_args[28] is q_pe_out
    assert k_args[29] == q_pe_out.stride(0)
    assert k_args[30] == q_pe_out.stride(1)

    with pytest.raises(AssertionError, match="quantize_mqa=False"):
        dsv32_kernels.fused_q(
            pos,
            q_pe,
            cos_sin,
            None,
            None,
            ql_nope,
            q_scale,
            None,
            0.0,
            0.0,
            has_indexer=False,
            quantize_mqa=True,
            q_pe_out=q_pe_out,
        )

    with pytest.raises(AssertionError):
        dsv32_kernels.fused_q(
            pos,
            q_pe,
            cos_sin,
            None,
            None,
            ql_nope,
            q_scale,
            None,
            0.0,
            0.0,
            has_indexer=False,
            quantize_mqa=False,
            q_pe_out=torch.empty((t + 1, h, rope_dim), dtype=torch.bfloat16),
        )

    with pytest.raises(AssertionError):
        dsv32_kernels.fused_q(
            pos,
            q_pe,
            cos_sin,
            None,
            None,
            ql_nope,
            q_scale,
            None,
            0.0,
            0.0,
            has_indexer=False,
            quantize_mqa=False,
            q_pe_out=torch.empty((t, rope_dim, h), dtype=torch.bfloat16).transpose(
                1, 2
            ),
        )


def test_flashattn_mla_sparse_accepts_packed_q_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FlashAttnMLASparseImpl._forward_mqa_kernel splits a single packed q tensor."""
    pytest.importorskip("vllm.vllm_flash_attn", exc_type=ImportError)
    from vllm.v1.attention.backends.mla import flashattn_mla_sparse as fa_sparse

    t, h, kv_lora_rank, qk_rope_dim, block_size = 3, 4, 8, 4, 2
    impl = fa_sparse.FlashAttnMLASparseImpl.__new__(fa_sparse.FlashAttnMLASparseImpl)
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope_dim
    impl.scale = 0.5
    impl.cu_seqlens_q_buffer = torch.arange(t + 2, dtype=torch.int32)

    recorded: dict[str, torch.Tensor] = {}

    def _fake_fa_varlen(**kwargs):
        recorded["q"] = kwargs["q"]
        recorded["q_v"] = kwargs["q_v"]
        return torch.zeros((t, h, kv_lora_rank), dtype=kwargs["q"].dtype)

    monkeypatch.setattr(fa_sparse, "flash_attn_varlen_func", _fake_fa_varlen)

    packed_q = torch.randn((t, h, kv_lora_rank + qk_rope_dim), dtype=torch.bfloat16)
    kv_cache = torch.zeros(
        (2, block_size, kv_lora_rank + qk_rope_dim), dtype=torch.bfloat16
    )
    topk = torch.zeros((t, 2), dtype=torch.int32)
    valid = torch.full((t,), 2, dtype=torch.int32)

    out, lse = impl._forward_mqa_kernel(
        packed_q,
        kv_cache,
        topk,
        valid,
        layer=SimpleNamespace(),  # type: ignore[arg-type]
        block_size=block_size,
        is_decode=True,
    )
    assert out.shape == (t, h, kv_lora_rank)
    assert lse is None
    assert torch.equal(recorded["q_v"], packed_q[..., :kv_lora_rank])
    assert torch.equal(recorded["q"], packed_q[..., kv_lora_rank:])


def test_mla_attention_prepare_mqa_query_dcp_zero_copy_cat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MLAAttention._prepare_mqa_query pre-concatenates BF16 DCP queries in place
    without calling torch.cat."""
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    b, n, p, lora, rope = 3, 2, 4, 8, 2
    gen = torch.Generator().manual_seed(77)
    q_nope = torch.randn((b, n, p), generator=gen, dtype=torch.bfloat16)
    q_pe = torch.randn((b, n, rope), generator=gen, dtype=torch.bfloat16)
    q_full = torch.cat([q_nope, q_pe], dim=-1)
    w_uk_t = torch.randn((n, p, lora), generator=gen, dtype=torch.bfloat16)

    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.qk_nope_head_dim = p
    layer.qk_rope_head_dim = rope
    layer.kv_lora_rank = lora
    layer.q_pad_num_heads = None
    layer.use_pcp = False
    layer.dcp_q_replicate = False
    layer.kv_cache_dtype = "auto"
    layer.is_aiter_triton_fp4_bmm_enabled = False
    layer.is_aiter_triton_fp8_bmm_enabled = False
    layer.is_amx_bmm_enabled = False
    layer.W_UK_T = w_uk_t
    layer.W_UK_T_dcp_qrep = None
    layer.W_UK_T_mxfp8 = None
    layer.W_UK_T_dcp_qrep_mxfp8 = None
    layer.impl = SimpleNamespace(
        dcp_world_size=4,
        pcp_world_size=1,
        supports_quant_query_input=False,
    )  # type: ignore[assignment]
    gathered_inputs: list[torch.Tensor] = []

    def _record_query_gather(q: torch.Tensor) -> torch.Tensor:
        gathered_inputs.append(q)
        return q

    layer.dcp_manager = SimpleNamespace(query_gather=_record_query_gather)  # type: ignore[assignment]
    layer._apply_lora_projection = lambda *_a, **_k: None  # type: ignore[assignment]

    orig_cat = torch.cat
    cat_calls = 0

    def _spy_cat(*args, **kwargs):
        nonlocal cat_calls
        cat_calls += 1
        return orig_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", _spy_cat)

    result = layer._prepare_mqa_query(q_full, qrep_decode=False, gather_query=True)

    assert cat_calls == 0
    assert len(gathered_inputs) == 1
    assert isinstance(result, torch.Tensor)
    assert result.is_contiguous()
    expected = orig_cat(
        [torch.bmm(q_nope.transpose(0, 1), w_uk_t).transpose(0, 1), q_pe], dim=-1
    )
    assert torch.equal(result, expected)


class _FakeCudaEnv:
    """Minimal CPU simulator of CUDA streams & events recording launch order."""

    def __init__(self) -> None:
        self.trace: list[tuple[str, Any]] = []
        self.created_streams: list[Any] = []
        self.created_events: list[Any] = []
        self.next_handle = 100
        self.main_stream = self._make_stream("main")
        self.active_stream = self.main_stream

    def _make_stream(self, name: str | None = None):
        env = self
        handle = self.next_handle
        self.next_handle += 1
        label = name or f"pool_{len(self.created_streams)}"

        class _FakeStream:
            def __init__(self) -> None:
                self.cuda_stream = handle
                self.name = label

            def wait_event(self, ev: Any) -> None:
                env.trace.append(("wait_event", (self.name, ev.name)))

        s = _FakeStream()
        if name is None:
            self.created_streams.append(s)
        return s

    def make_event(self):
        env = self
        label = f"ev_{len(self.created_events)}"

        class _FakeEvent:
            def __init__(self) -> None:
                self.name = label

            def record(self, stream: Any) -> None:
                env.trace.append(("record_event", (self.name, stream.name)))

        ev = _FakeEvent()
        self.created_events.append(ev)
        return ev

    @contextmanager
    def stream_ctx(self, stream: Any):
        prev = self.active_stream
        self.active_stream = stream
        try:
            yield
        finally:
            self.active_stream = prev

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(dcp, "_DCP_LSE_OVERLAP_STATES", {})
        monkeypatch.setattr(
            torch.cuda, "Stream", lambda device=None: self._make_stream()
        )
        monkeypatch.setattr(torch.cuda, "Event", self.make_event)
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda device=None: self.active_stream
        )
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
        monkeypatch.setattr(torch.cuda, "stream", self.stream_ctx)


@pytest.mark.parametrize("is_base_e", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_empty_shards", [False, True])
def test_cp_lse_ag_rs_v_first_overlapped_matches_reference_and_stream_order(
    monkeypatch: pytest.MonkeyPatch,
    is_base_e: bool,
    dtype: torch.dtype,
    with_empty_shards: bool,
) -> None:
    """Overlapped ag_rs_v_first matches non-overlapped bit-for-bit and issues
    LSE all_gather on main_stream concurrently with W_UV BMM on side_stream."""
    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )

    world_size = 4
    heads_per_rank = 4
    total_heads = world_size * heads_per_rank
    batch_tokens = 12
    kv_lora_rank = 32
    v_head_dim = 16

    gen = torch.Generator().manual_seed(
        500 + (100 if is_base_e else 0) + (20 if with_empty_shards else 0)
    )
    outs_per_rank = [
        torch.randn(
            (batch_tokens, total_heads, kv_lora_rank), generator=gen, dtype=dtype
        )
        * 0.1
        for _ in range(world_size)
    ]
    lses_per_rank = [
        torch.randn((batch_tokens, total_heads), generator=gen, dtype=torch.float32)
        for _ in range(world_size)
    ]
    w_uv = (
        torch.randn((total_heads, kv_lora_rank, v_head_dim), generator=gen, dtype=dtype)
        * 0.05
    )

    seq_lens_per_rank: list[torch.Tensor | None] = [None] * world_size
    query_start_loc: torch.Tensor | None = None
    if with_empty_shards:
        query_start_loc = torch.arange(batch_tokens + 1, dtype=torch.int32)
        for r in range(world_size):
            sl = torch.full((batch_tokens,), 8 + r, dtype=torch.int32)
            if r == 0:
                sl[::2] = 0
            seq_lens_per_rank[r] = sl

    # Baseline: VLLM_DCP_OVERLAP_LSE_AG=0 (serialized BMM -> LSE AG -> correct -> RS).
    monkeypatch.setattr(dcp.envs, "VLLM_DCP_OVERLAP_LSE_AG", False)
    ref_mesh = _SimulatedDCPMesh(world_size)

    def _run(rank: int, group: Any, attn_out: torch.Tensor, lse: torch.Tensor):
        out = torch.empty((batch_tokens, heads_per_rank * v_head_dim), dtype=dtype)
        dcp._cp_lse_ag_rs_v_first(
            attn_out,
            lse,
            w_uv,
            out,
            group,
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[rank],
            query_start_loc=query_start_loc,
            use_dbo_handoff=True,
        )
        return out

    baseline_outputs = ref_mesh.run_all_ranks(outs_per_rank, lses_per_rank, _run)

    # Candidate: overlapped path enabled via fake CUDA streams/events.
    fake_cuda = _FakeCudaEnv()
    fake_cuda.install(monkeypatch)
    monkeypatch.setattr(dcp.envs, "VLLM_DCP_OVERLAP_LSE_AG", True)
    monkeypatch.setattr(dcp, "_should_overlap_lse_ag", lambda _o, _l: True)

    orig_bmm = torch.bmm
    orig_correct = _cpu_correct_attn_out

    def _traced_bmm(a, b, *, out=None):
        fake_cuda.trace.append(
            (
                "bmm",
                (fake_cuda.active_stream.name, out is not None and out.is_contiguous()),
            )
        )
        return orig_bmm(a, b, out=out)

    def _traced_correct(out, lses, cp_rank, ctx, is_lse_base_on_e=True):
        fake_cuda.trace.append(("correct_attn_out", fake_cuda.active_stream.name))
        return orig_correct(out, lses, cp_rank, ctx, is_lse_base_on_e=is_lse_base_on_e)

    monkeypatch.setattr(torch, "bmm", _traced_bmm)
    monkeypatch.setattr(dcp, "correct_attn_out", _traced_correct)

    ovl_mesh = _SimulatedDCPMesh(world_size)

    def _run_ovl(rank: int, group: Any, attn_out: torch.Tensor, lse: torch.Tensor):
        orig_ag = group.all_gather
        orig_rs = group.reduce_scatter

        def _traced_ag(t, dim=0):
            fake_cuda.trace.append(("all_gather", fake_cuda.active_stream.name))
            return orig_ag(t, dim=dim)

        def _traced_rs(t, dim=0):
            fake_cuda.trace.append(("reduce_scatter", fake_cuda.active_stream.name))
            return orig_rs(t, dim=dim)

        group.all_gather = _traced_ag
        group.reduce_scatter = _traced_rs
        return _run(rank, group, attn_out, lse)

    ovl_outputs = ovl_mesh.run_all_ranks(outs_per_rank, lses_per_rank, _run_ovl)

    for r in range(world_size):
        assert torch.equal(ovl_outputs[r], baseline_outputs[r])

    # Cached once per device across all ranks in this process.
    assert len(fake_cuda.created_streams) == 2
    assert len(fake_cuda.created_events) == 2

    # Check exact fork -> AG(main) -> BMM(side, contiguous out) -> join ->
    # correct/RS(main) sequence on the first rank's invocation.
    per_rank_events = fake_cuda.trace[:8]
    assert per_rank_events == [
        ("record_event", ("ev_0", "main")),
        ("wait_event", ("pool_0", "ev_0")),
        ("all_gather", "main"),
        ("bmm", ("pool_0", True)),
        ("record_event", ("ev_1", "pool_0")),
        ("wait_event", ("main", "ev_1")),
        ("correct_attn_out", "main"),
        ("reduce_scatter", "main"),
    ]


def test_dcp_lse_overlap_toggle_cache_and_dbo_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies VLLM_DCP_OVERLAP_LSE_AG=0, DBO guard, stream caching, and
    stream_a/stream_b collision avoidance."""
    fake_cuda = _FakeCudaEnv()
    fake_cuda.install(monkeypatch)
    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )

    class _FakeCudaTensor:
        is_cuda = True

    cuda_stub = _FakeCudaTensor()

    # Env toggle disables overlap even for CUDA tensors.
    monkeypatch.setattr(dcp.envs, "VLLM_DCP_OVERLAP_LSE_AG", False)
    monkeypatch.setattr(dcp, "dbo_enabled", lambda _s=None: False)
    assert not dcp._should_overlap_lse_ag(cuda_stub, cuda_stub)  # type: ignore[arg-type]

    # Env enabled + no DBO -> overlap active; DBO all-reduce-overlap -> disabled.
    monkeypatch.setattr(dcp.envs, "VLLM_DCP_OVERLAP_LSE_AG", True)
    assert dcp._should_overlap_lse_ag(cuda_stub, cuda_stub)  # type: ignore[arg-type]
    monkeypatch.setattr(
        dcp, "dbo_enabled", lambda sched=None: sched == "all-reduce-overlap"
    )
    assert not dcp._should_overlap_lse_ag(cuda_stub, cuda_stub)  # type: ignore[arg-type]

    # CPU tensors never overlap and allocate zero streams/events.
    cpu_t = torch.empty((2, 4, 8))
    monkeypatch.setattr(dcp, "dbo_enabled", lambda _s=None: False)
    assert not dcp._should_overlap_lse_ag(cpu_t, cpu_t)
    assert len(fake_cuda.created_streams) == 0
    assert len(fake_cuda.created_events) == 0

    # Stream/event cache allocates once per device and avoids colliding with
    # main_stream.
    dev = torch.device("cuda:0")
    s1, ef1, ej1 = dcp._get_dcp_lse_overlap_state(dev, fake_cuda.main_stream)
    s2, ef2, ej2 = dcp._get_dcp_lse_overlap_state(dev, fake_cuda.main_stream)
    assert (s1, ef1, ej1) == (s2, ef2, ej2)
    assert len(fake_cuda.created_streams) == 2
    assert len(fake_cuda.created_events) == 2

    # When main_stream matches stream_a's raw handle, stream_b is selected instead.
    s_alt, ef3, ej3 = dcp._get_dcp_lse_overlap_state(dev, s1)
    assert s_alt.cuda_stream != s1.cuda_stream
    assert (ef3, ej3) == (ef1, ej1)
    assert len(fake_cuda.created_streams) == 2


def test_calibration_ag_rs_v_uses_overlap_helper_and_cache_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Startup calibration exercises `_cp_lse_ag_rs_v_first` (measuring overlap)
    and keys its disk cache by `VLLM_DCP_OVERLAP_LSE_AG`."""
    import json

    from vllm.v1.attention.ops import dcp_comm_calibration as cal_mod

    group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        ranks=[0, 1, 2, 3],
        cpu_group=None,
        device_group=object(),
        device_communicator=None,
    )
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_b12x_pcie_dcp_a2a", lambda *a, **k: None)

    v_first_calls: list[bool] = []

    def _spy_v_first(*args, use_dbo_handoff: bool = True, **kwargs):
        del args, kwargs
        v_first_calls.append(use_dbo_handoff)

    monkeypatch.setattr(dcp, "_cp_lse_ag_rs_v_first", _spy_v_first)
    monkeypatch.setattr(
        dcp,
        "cp_lse_ag_out_rs",
        lambda po, _lse, **_k: torch.zeros(
            (po.shape[0], po.shape[1] // group.world_size, po.shape[2]),
            dtype=po.dtype,
        ),
    )

    def _run_timer(fn, _dev):
        fn()
        return 10.0

    for overlap_flag in (True, False):
        monkeypatch.setattr(cal_mod.envs, "VLLM_DCP_OVERLAP_LSE_AG", overlap_flag)
        mgr = dcp.MLADCPManager(
            vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            num_heads=8,
            query_head_dim=576,
            output_head_dim=512,
            query_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            padded_num_heads=None,
            is_lse_base_on_e=False,
            use_pcp=False,
            dcp_q_replicate=True,
            v_head_dim=256,
        )
        calibrate_dcp_combine_policy(
            mgr, capture_sizes=[1, 16], cache_dir=tmp_path, timer=_run_timer
        )

    assert len(v_first_calls) >= 2
    assert all(flag is False for flag in v_first_calls)

    cache_file = tmp_path / "dcp_combine_policy_0-1-2-3.json"
    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    overlap_flags = {v["key"]["overlap_lse_ag"] for v in saved.values()}
    assert overlap_flags == {True, False}


def test_mla_process_weights_preprocessed_restores_dcp_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IPC-cached weights preloaded at DCP=1 must still materialize W_UV_dcp,
    W_UK_T_dcp_qrep, and real dcp_manager.device on a DCP>1 worker."""
    from vllm.model_executor.layers.attention import mla_attention as mla_mod

    dcp_world = 4
    w_uk_t = torch.arange(2 * 3 * 4, dtype=torch.bfloat16).view(2, 3, 4)
    w_uv = torch.arange(2 * 4 * 5, dtype=torch.bfloat16).view(2, 4, 5)

    class _FakeDcpGroup:
        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            return x.repeat_interleave(dcp_world, dim=dim)

    monkeypatch.setattr(mla_mod, "is_weights_pre_processed", lambda: True)
    monkeypatch.setattr(mla_mod, "restore_mla_mxfp8_weight", lambda *_a, **_k: False)
    monkeypatch.setattr(mla_mod, "get_dcp_group", lambda: _FakeDcpGroup())
    monkeypatch.setattr(mla_mod, "set_default_quant_scales", lambda *_a, **_k: None)

    attn = mla_mod.MLAAttention.__new__(mla_mod.MLAAttention)
    torch.nn.Module.__init__(attn)
    attn.act_dtype = torch.bfloat16
    attn.is_amx_bmm_enabled = False
    attn.dcp_q_replicate = True
    attn.num_heads = 2
    attn.qk_nope_head_dim = 3
    attn.kv_lora_rank = 4
    attn.v_head_dim = 5
    attn.quant_config = None
    attn.layer_name = "test_mla"
    attn.W_UK_T = torch.nn.Parameter(w_uk_t.clone(), requires_grad=False)
    attn.W_UV = torch.nn.Parameter(w_uv.clone(), requires_grad=False)
    attn.W_UK_T_dcp_qrep = None
    attn.W_UV_dcp = None
    attn.W_UV_mxfp8 = None
    attn.impl = SimpleNamespace(  # type: ignore[assignment]
        process_weights_after_loading=lambda _dt: None
    )
    attn.dcp_manager = SimpleNamespace(
        device=torch.device("meta"),
        v_up_proj_combine=lambda *_a, **_k: None,
    )  # type: ignore[assignment]

    attn.process_weights_after_loading()

    assert attn.dcp_manager is not None
    assert attn.dcp_manager.device == w_uv.device
    assert attn.W_UK_T_dcp_qrep is not None
    assert attn.W_UK_T_dcp_qrep.shape == (2 * dcp_world, 3, 4)
    assert attn.W_UV_dcp is not None
    assert attn.W_UV_dcp.shape == (2 * dcp_world, 4, 5)
    assert torch.equal(attn.W_UV_dcp, w_uv.repeat_interleave(dcp_world, dim=0))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mask_dcp_empty_shards_matches_reference(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device unavailable")
    for b, h, num_seqs, dtype in (
        (128, 96, 32, torch.float32),
        (17, 12, 5, torch.bfloat16),
        (8, 96, 1, torch.float32),
    ):
        torch.manual_seed(42)
        lse = torch.randn(b, h, device=device, dtype=dtype)
        qsl = torch.linspace(0, max(1, b - 3), num_seqs + 1, device=device).to(
            torch.int32
        )
        qsl[0] = 0
        seq_lens = torch.randint(0, 4, (num_seqs,), device=device, dtype=torch.int32)
        seq_lens[0] = 0
        ref = lse.clone()
        ri = torch.arange(b, device=device, dtype=qsl.dtype)
        si = torch.searchsorted(qsl[1:], ri, right=True).clamp_max(num_seqs - 1)
        empty = (ri >= qsl[-1]) | (seq_lens[si] == 0)
        ref.masked_fill_(empty[:, None], float("-inf"))
        dcp.mask_dcp_empty_shards_(lse, seq_lens, qsl)
        assert torch.equal(lse, ref)
