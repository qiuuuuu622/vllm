# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Kimi-K3 AMD SP prefill collectives, barriers, and Wave 15C."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from vllm.models.kimi_k3.amd import sequence_parallel as sp_mod
from vllm.models.kimi_k3.amd.ops import sp_collectives as spc


@dataclass
class _EventLog:
    barriers: list[tuple[str, int]] = field(default_factory=list)
    ops: list[tuple[str, str]] = field(default_factory=list)
    launches: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = field(
        default_factory=list
    )
    stream_id: int = 1


class _FakeHandle:
    def __init__(self, name: str, log: _EventLog) -> None:
        self._name = name
        self._log = log

    def barrier(self, channel: int = 0) -> None:
        self._log.barriers.append((self._name, channel))
        self._log.ops.append(("barrier", self._name))


class _FakeBuf:
    """In-memory replacement for symmetric-memory `_Buf` with access logging."""

    def __init__(
        self,
        cap: int,
        dtype: torch.dtype,
        dev: torch.device,
        group_name: str,
        *,
        name: str,
        world: int,
        log: _EventLog,
    ) -> None:
        self.t = torch.zeros(cap, dtype=dtype, device=dev)
        self.h = _FakeHandle(name, log)
        self.ptrs = torch.zeros(world, dtype=torch.int64, device=dev)
        self.a32 = torch.zeros(world, dtype=torch.int64, device=dev)


class _StubKernel:
    def __init__(self, op_name: str, log: _EventLog) -> None:
        self._op_name = op_name
        self._log = log

    def __getitem__(self, grid: Any):
        def _launch(*args: Any, **kwargs: Any) -> None:
            self._log.ops.append((self._op_name, ""))
            self._log.launches.append((self._op_name, grid, args, kwargs))

        return _launch


def _make_collectives(
    monkeypatch: pytest.MonkeyPatch,
    *,
    opt_barriers: bool,
    rank: int = 0,
    world: int = 8,
    max_rows: int = 128,
    max_width: int = 256,
) -> tuple[spc.SPCollectives, _EventLog]:
    log = _EventLog()

    for attr in (
        "_push_rs_rows",
        "_push_rs_rows_fast",
        "_push_sum_rs_fast",
        "_sum_slots",
        "_push_rs_cols",
        "_push_rs_cols_fast",
        "_pull_ag_rows",
        "_pull_ag_rows_fast",
        "_push_vec",
        "_sum_vec",
    ):
        monkeypatch.setattr(spc, attr, _StubKernel(attr, log))

    if not hasattr(spc.triton, "next_power_of_2"):
        monkeypatch.setattr(
            spc.triton,
            "next_power_of_2",
            lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length(),
            raising=False,
        )
    if not hasattr(spc.triton, "cdiv"):
        monkeypatch.setattr(
            spc.triton,
            "cdiv",
            lambda a, b: (a + b - 1) // b,
            raising=False,
        )

    comm = spc.SPCollectives(
        "tp:test",
        rank=rank,
        world=world,
        max_rows=max_rows,
        dev=torch.device("cpu"),
        max_width=max_width,
        opt_barriers=opt_barriers,
    )

    def _fake_buf(
        name: str,
        numel: int,
        dtype: torch.dtype = torch.bfloat16,
        max_width: int | None = None,
    ) -> _FakeBuf:
        b: Any = comm.bufs.get(name)
        if b is None:
            width = comm.max_width if max_width is None else max_width
            cap = max(
                numel,
                comm.max_rows * (width if dtype == torch.bfloat16 else comm.world),
            )
            b = _FakeBuf(
                cap,
                dtype,
                comm.dev,
                comm.group_name,
                name=name,
                world=comm.world,
                log=log,
            )
            comm.bufs[name] = b
            comm._dirty_epoch[name] = comm._epoch
            if comm._sync_buf is None:
                comm._sync_buf = b
        assert b.t.numel() >= numel and b.t.dtype == dtype, (name, numel, b.t.numel())
        return b

    def _fake_stage(src: torch.Tensor, dst: torch.Tensor) -> None:
        dst.copy_(src)
        log.ops.append(("stage", ""))

    monkeypatch.setattr(comm, "_buf", _fake_buf)
    monkeypatch.setattr(comm, "_current_stream_id", lambda: log.stream_id)
    monkeypatch.setattr(comm, "_stage", _fake_stage)
    return comm, log


def _mock_cuda_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, list[str]]:
    recorded: list[str] = []

    class _FakeStream:
        def wait_stream(self, _other: Any) -> None:
            recorded.append("wait_stream")

        def wait_event(self, _ev: Any) -> None:
            recorded.append("wait_event")

    class _FakeEvent:
        def record(self, _stream: Any = None) -> None:
            recorded.append("record_event")

    fake_stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_kw: fake_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)
    return fake_stream, recorded


def _run_kimi_k31_step(
    comm: spc.SPCollectives,
    *,
    num_moe_layers: int = 92,
    num_aux_ags: int = 5,
) -> None:
    """Replay the legacy collective schedule of one Kimi-K3.1 93-layer SP step."""
    R = 16
    H = 128
    T = R * comm.world
    C = T // 2
    L = 128
    cw = L // comm.world
    x_own = torch.zeros((R, H), dtype=torch.bfloat16)
    packed = torch.zeros((R, 64), dtype=torch.bfloat16)
    partial_chunk = torch.zeros((C, H), dtype=torch.bfloat16)
    lat = torch.zeros((T, L), dtype=torch.bfloat16)
    out_ag = torch.zeros((T, H), dtype=torch.bfloat16)
    out_packed = torch.zeros((T, 64), dtype=torch.bfloat16)
    out_rs = torch.zeros((R, H), dtype=torch.bfloat16)
    lat_cols = torch.zeros((T, cw), dtype=torch.bfloat16)
    ss_part = torch.zeros((T,), dtype=torch.float32)
    ss = torch.zeros((T,), dtype=torch.float32)

    def _ag(src: torch.Tensor, name: str, dst: torch.Tensor) -> None:
        comm.ag_stage(src, name)
        comm.ag_pull(name, dst, 0, 2, R, 32)
        comm.ag_pull(name, dst, 1, 2, R, 32)

    def _rs_pipelined() -> None:
        comm.rs_chunk(partial_chunk, "p", 32, 0, 2, R, out_rs)
        comm.rs_chunk(partial_chunk, "p", 32, 1, 2, R, out_rs)

    # Layer 0: dense MLP layer (attn AG + o_proj RS + dense MLP AG + dense MLP RS).
    _ag(x_own, "x", out_ag)
    _rs_pipelined()
    _ag(x_own, "x", out_ag)
    _rs_pipelined()

    # Layers 1..92: MoE layers.
    for _ in range(num_moe_layers):
        _ag(x_own, "x", out_ag)
        _rs_pipelined()
        if comm.opt_barriers:
            comm.ag_stage_pair(packed, "r", x_own, "x", max_width1=packed.shape[1])
            comm.ag_pull("r", out_packed, 0, 2, R, 32)
            comm.ag_pull("r", out_packed, 1, 2, R, 32)
            comm.ag_pull("x", out_ag, 0, 2, R, 32)
            comm.ag_pull("x", out_ag, 1, 2, R, 32)
        else:
            _ag(packed, "p", out_packed)
            _ag(x_own, "x", out_ag)
        comm.rs_cols(lat, "p", 32, out=lat_cols, ss=ss_part)
        comm.allreduce_vec(ss_part, "v", out=ss)
        _rs_pipelined()

    # Final norm AG + aux residual AGs.
    _ag(x_own, "x", out_ag)
    for _ in range(num_aux_ags):
        _ag(x_own, "x", out_ag)


def test_kimi_k31_steady_state_barrier_count_reduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify legacy schedule reproduces 1,400 barriers/step and optimized mode
    cuts steady-state barriers by ~46% while preserving cross-step fencing."""
    comm_legacy, log_legacy = _make_collectives(monkeypatch, opt_barriers=False)
    _run_kimi_k31_step(comm_legacy)
    step1_legacy = len(log_legacy.barriers)
    log_legacy.barriers.clear()
    _run_kimi_k31_step(comm_legacy)
    step2_legacy = len(log_legacy.barriers)

    # Exact trace match: 284*2 (AG) + 186*2 (RS post) + 92 (MoE shared_and_up RS
    # pre) + 92*2 (rs_cols) + 92*2 (allreduce_vec) = 1,400 on steady steps
    # (step 1 has +1 on layer 0 o_proj because _last["p"] is empty).
    assert step1_legacy == 1401
    assert step2_legacy == 1400

    comm_opt, log_opt = _make_collectives(monkeypatch, opt_barriers=True)
    _run_kimi_k31_step(comm_opt)
    step1_opt = len(log_opt.barriers)
    log_opt.barriers.clear()
    _run_kimi_k31_step(comm_opt)
    step2_opt = len(log_opt.barriers)

    # Steady-state optimized breakdown:
    # - Layer 0 attn AG: 2 (cross-step fence after step 1 trailing "x" AGs)
    # - Layer 0 o_proj RS + dense AG + dense RS: 2 + 1 + 2 = 5
    # - 92 MoE layers * 8 barriers (attn AG=1, o_proj=2, pair AG=1, rs_cols=1,
    #   allreduce_vec=1, shared_and_up=2) = 736
    # - Final AG (1) + 5 back-to-back aux AGs on "x" (5 * 2 = 10) = 11
    # Total = 2 + 5 + 736 + 11 = 754 (46.1% reduction vs 1,400).
    assert step2_opt == 754
    # Cold step 1 allocates 4 buffers ("x", "p", "r", "v") -> +3 extra initial
    # fences on ("p", "r", "v") vs steady state ("x" already takes a pre-barrier
    # on step 2 due to trailing step-1 aux AGs).
    assert step1_opt == step2_opt + 3
    # Every barrier in opt_barriers mode uses the single canonical sync handle.
    assert {name for name, _ in log_opt.barriers} == {"x"}
    # Compact routing buffer `"r"` was sized to packed width (64), not max_width (256).
    assert comm_opt.bufs["r"].t.numel() == comm_opt.max_rows * 64
    assert comm_opt.bufs["x"].t.numel() == comm_opt.max_rows * 256


def test_wave15c_aux_on_r_eliminates_wasted_pre_barriers_and_collisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interleaved aux AGs on full-width buffer 'r' + non-colliding final buffer
    eliminate all 5 wasted aux pre-barriers (and cross-step barrier when
    end_layer is not an aux layer) without any buffer width collision."""
    comm, log = _make_collectives(monkeypatch, opt_barriers=True)
    R, H = 16, 128
    T = R * comm.world
    C = T // 2
    L = 128
    cw = L // comm.world
    x_own = torch.zeros((R, H), dtype=torch.bfloat16)
    packed = torch.zeros((R, 64), dtype=torch.bfloat16)
    partial_chunk = torch.zeros((C, H), dtype=torch.bfloat16)
    lat = torch.zeros((T, L), dtype=torch.bfloat16)
    out_ag = torch.zeros((T, H), dtype=torch.bfloat16)
    out_packed = torch.zeros((T, 64), dtype=torch.bfloat16)
    out_rs = torch.zeros((R, H), dtype=torch.bfloat16)
    lat_cols = torch.zeros((T, cw), dtype=torch.bfloat16)
    ss_part = torch.zeros((T,), dtype=torch.float32)
    ss = torch.zeros((T,), dtype=torch.float32)

    def _run_step(aux_layers: set[int]) -> None:
        # Layer 0: dense MLP
        comm.ag_stage(x_own, "x")
        comm.ag_pull("x", out_ag, 0, 2, R, 112)
        comm.ag_pull("x", out_ag, 1, 2, R, 56)
        comm.rs_chunk(partial_chunk, "p", 56, 0, 2, R, out_rs)
        comm.rs_chunk(partial_chunk, "p", 112, 1, 2, R, out_rs)
        comm.ag_stage(x_own, "x")
        comm.ag_pull_all("x", out_ag, 2, R, 112)
        comm.rs_chunk(partial_chunk, "p", 112, 0, 2, R, out_rs)
        comm.rs_chunk(partial_chunk, "p", 112, 1, 2, R, out_rs)
        if 1 in aux_layers:
            comm.ag_stage(x_own, "r")
            comm.ag_pull_all("r", out_ag, 2, R, 112)

        # Layers 1..92: 92 MoE layers
        for idx in range(1, 93):
            comm.ag_stage(x_own, "x")
            comm.ag_pull("x", out_ag, 0, 2, R, 112)
            comm.ag_pull("x", out_ag, 1, 2, R, 56)
            comm.rs_chunk(partial_chunk, "p", 56, 0, 2, R, out_rs)
            comm.rs_chunk(partial_chunk, "p", 112, 1, 2, R, out_rs)
            # Full-width "r" (max_width1=None) so aux AGs fit cleanly.
            comm.ag_stage_pair(packed, "r", x_own, "x")
            comm.ag_pull_all("r", out_packed, 2, R, 112)
            comm.ag_pull_all("x", out_ag, 2, R, 56)
            comm.rs_cols(lat, "p", 112, out=lat_cols, ss=ss_part)
            comm.allreduce_vec(ss_part, "v", out=ss)
            comm.rs_chunk(partial_chunk, "p", 56, 0, 2, R, out_rs)
            comm.rs_chunk(partial_chunk, "p", 112, 1, 2, R, out_rs)
            if (idx + 1) in aux_layers:
                comm.ag_stage(x_own, "r")
                comm.ag_pull_all("r", out_ag, 2, R, 112)

        final_buf = "x" if 93 in aux_layers else "r"
        comm.ag_stage(x_own, final_buf)
        comm.ag_pull_all(final_buf, out_ag, 2, R, 112)

    # Case 1: 5 aux layers not including end_layer=93 (e.g. 15, 31, 47, 63, 79).
    aux_mid = {15, 31, 47, 63, 79}
    _run_step(aux_mid)
    log.barriers.clear()
    _run_step(aux_mid)
    # Every single AG (93 attn + 1 dense + 92 pair + 5 aux + 1 final) = 1 barrier,
    # zero pre-barriers anywhere: 1 + 5 + 92*8 + 5 + 1 = 748 (down from 754!).
    assert len(log.barriers) == 748
    assert comm.bufs["r"].t.numel() == comm.max_rows * comm.max_width

    # Case 2: 5 aux layers including end_layer=93 (e.g. 18, 36, 54, 72, 93).
    aux_end = {18, 36, 54, 72, 93}
    _run_step(aux_end)
    log.barriers.clear()
    _run_step(aux_end)
    # Only the cross-step fence on layer 0 attn AG ("x" -> "x") remains: 749!
    assert len(log.barriers) == 749


def test_opt_barriers_env_and_sp_state_ag_pair_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `VLLM_K3_SP_PREFILL_OPT_BARRIERS` env parsing and `_SPState.ag_pair_async`
    unsplit default (1 pull + 1 event per buffer) and optional chunked mode."""
    from vllm import envs

    monkeypatch.delenv("VLLM_K3_SP_PREFILL_OPT_BARRIERS", raising=False)
    assert envs.VLLM_K3_SP_PREFILL_OPT_BARRIERS is True
    monkeypatch.setenv("VLLM_K3_SP_PREFILL_OPT_BARRIERS", "0")
    assert envs.VLLM_K3_SP_PREFILL_OPT_BARRIERS is False

    comm, log = _make_collectives(monkeypatch, opt_barriers=True)
    fake_stream, _ = _mock_cuda_streams(monkeypatch)

    state = object.__new__(sp_mod._SPState)
    state.world = 8
    state.rank = 0
    state.dev = torch.device("cpu")
    state.comm = comm
    state.side = fake_stream

    x1 = torch.zeros((16, 64), dtype=torch.bfloat16)
    x2 = torch.zeros((16, 128), dtype=torch.bfloat16)
    state.ag_pair_async(x1, "r", 112, x2, "x", 56, max_width1=64)
    comm.ag_stage(x2, "p")
    log.barriers.clear()
    log.launches.clear()

    # Default unsplit mode: 1 shared barrier, 1 pull launch + 1 event per buffer.
    out1, evs1, out2, evs2 = state.ag_pair_async(
        x1, "r", 112, x2, "x", 56, max_width1=64
    )
    assert out1.shape == (128, 64)
    assert out2.shape == (128, 128)
    assert len(evs1) == 1
    assert len(evs2) == 1
    assert len(log.barriers) == 1
    pull_ops = [op for op, *_ in log.launches if op.startswith("_pull_ag_rows")]
    assert pull_ops == ["_pull_ag_rows_fast", "_pull_ag_rows_fast"]

    # Explicit chunked mode emits `_CHUNKS` pulls & events per buffer.
    comm.ag_stage(x2, "p")
    log.barriers.clear()
    log.launches.clear()
    _, c_evs1, _, c_evs2 = state.ag_pair_async(
        x1, "r", 112, x2, "x", 56, max_width1=64, chunked1=True, chunked2=True
    )
    assert len(c_evs1) == sp_mod._CHUNKS
    assert len(c_evs2) == sp_mod._CHUNKS
    assert len(log.barriers) == 1
    pull_ops = [op for op, *_ in log.launches if op.startswith("_pull_ag_rows")]
    assert len(pull_ops) == 2 * sp_mod._CHUNKS


def test_opt_barriers_always_fences_same_buffer_reuse_and_stream_switches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Back-to-back reuse of the same buffer or a stream change must never skip
    the pre-write barrier."""
    comm, log = _make_collectives(monkeypatch, opt_barriers=True)
    R, H = 16, 64
    x = torch.zeros((R, H), dtype=torch.bfloat16)
    y = torch.zeros((R, 32), dtype=torch.bfloat16)
    out_x = torch.zeros((R * comm.world, H), dtype=torch.bfloat16)

    # First use of "x": cold allocation -> pre + post = 2 barriers.
    comm.ag_stage(x, "x")
    comm.ag_pull("x", out_x, 0, 2, R, 32)
    assert len(log.barriers) == 2

    # Immediate reuse of "x" with no intervening barrier: MUST issue pre + post.
    log.barriers.clear()
    comm.ag_stage(x, "x")
    comm.ag_pull("x", out_x, 0, 2, R, 32)
    assert len(log.barriers) == 2

    # Intervening barrier on "r" makes "x" quiescent -> next "x" uses 1 barrier.
    log.barriers.clear()
    comm.ag_stage(y, "r", max_width=32)  # cold "r": pre + post = 2
    assert len(log.barriers) == 2
    log.barriers.clear()
    comm.ag_stage(x, "x")  # "x" is quiescent -> 1 barrier only!
    assert len(log.barriers) == 1

    # Now switch CUDA stream: quiescence must be conservatively invalidated!
    log.stream_id = 2
    log.barriers.clear()
    comm.ag_stage(y, "r", max_width=32)  # would have been 1, must be 2 on new stream
    assert len(log.barriers) == 2

    # ag_stage_pair rejects aliased buffer names.
    with pytest.raises(AssertionError):
        comm.ag_stage_pair(x, "x", y, "x")


def test_opt_barriers_rs_chunk_same_key_and_intervening_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `rs_chunk` elides pre-barrier after another buffer's barrier AND
    invalidates `_last` on stream switch."""
    comm, log = _make_collectives(monkeypatch, opt_barriers=True)
    R, H = 16, 64
    C = R * comm.world // 2
    chunk = torch.zeros((C, H), dtype=torch.bfloat16)
    out = torch.zeros((R, H), dtype=torch.bfloat16)
    x = torch.zeros((R, H), dtype=torch.bfloat16)

    # First rs_chunk sequence on "p": cold allocation -> pre + chunk0 + chunk1 = 3.
    comm.rs_chunk(chunk, "p", 56, 0, 2, R, out)
    comm.rs_chunk(chunk, "p", 112, 1, 2, R, out)
    assert len(log.barriers) == 3

    # Intervening AG on "x" clears "p" quiescence -> next rs_chunk uses 2 barriers.
    comm.ag_stage(x, "x")
    log.barriers.clear()
    comm.rs_chunk(chunk, "p", 56, 0, 2, R, out)
    comm.rs_chunk(chunk, "p", 112, 1, 2, R, out)
    assert len(log.barriers) == 2
    assert "p" in comm._last

    # Stream switch must clear `_last` and force pre-barrier on next rs_chunk.
    log.stream_id = 99
    log.barriers.clear()
    comm.rs_chunk(chunk, "p", 56, 0, 2, R, out)
    comm.rs_chunk(chunk, "p", 112, 1, 2, R, out)
    assert len(log.barriers) == 3


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_wave15c_cta_budget_divisibility_and_fast_dispatch(
    monkeypatch: pytest.MonkeyPatch, world: int
) -> None:
    """`ctas_for_world` satisfies both `ctas % world == 0` and
    `ctas % (world - 1) == 0` across world in (2, 4, 8), and triggers every
    vectorized fast collective kernel."""
    ctas_crit = spc.ctas_for_world(sp_mod._CTAS, world)
    ctas_ovl = spc.ctas_for_world(sp_mod._CTAS_OVERLAP, world)
    if world == 8:
        assert ctas_crit == 112
        assert ctas_ovl == 56
        assert ctas_crit + spc._SUM_CTAS <= 256
    if world > 1:
        assert ctas_crit % world == 0 and ctas_crit % (world - 1) == 0
        assert ctas_ovl % world == 0 and ctas_ovl % (world - 1) == 0
    else:
        assert ctas_crit >= 1 and ctas_ovl >= 1

    # CW = 448 for world=8 (3584/8); keep CW % 16 == 0 for every world.
    cw = 448 if world == 8 else 64
    L = cw * world
    R, H = 16, 128
    T = R * world
    C = T // 2
    comm, log = _make_collectives(
        monkeypatch, opt_barriers=True, world=world, max_rows=T, max_width=max(H, L)
    )
    lat = torch.zeros((T, L), dtype=torch.bfloat16)
    comm.rs_cols(lat, "p", ctas_crit)
    chunk0 = torch.zeros((C, H), dtype=torch.bfloat16)
    chunk1 = torch.zeros((C, H), dtype=torch.bfloat16)
    out_rs = torch.zeros((R, H), dtype=torch.bfloat16)
    comm.rs_chunk(chunk0, "p", ctas_ovl, 0, 2, R, out_rs)
    comm.rs_chunk(chunk1, "p", ctas_crit, 1, 2, R, out_rs)
    x_own = torch.zeros((R, H), dtype=torch.bfloat16)
    out_ag = torch.zeros((T, H), dtype=torch.bfloat16)
    comm.ag_stage(x_own, "x")
    comm.ag_pull_all("x", out_ag, 2, R, ctas_ovl)

    launched = [op for op, *_ in log.launches]
    if world > 1:
        assert "_push_rs_cols_fast" in launched
        assert "_push_rs_rows_fast" in launched
        assert "_push_sum_rs_fast" in launched
        assert "_pull_ag_rows_fast" in launched
        assert "_push_rs_cols" not in launched
        assert "_push_rs_rows" not in launched
        assert "_pull_ag_rows" not in launched
    else:
        # World=1 runs local reductions/copies only, zero remote pushes.
        assert "_push_rs_cols_fast" not in launched
        assert "_push_rs_rows_fast" not in launched


def test_wave15c_sp_state_per_chunk_ctas_and_unsplit_ag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `rs_pipelined` uses 56 CTAs for overlapped chunk 0 and 112 for
    critical chunk 1; `ag_async(chunked=True)` uses 112 then 56; unpipelined
    `ag()` issues one single `ag_pull_all` launch."""
    comm, log = _make_collectives(monkeypatch, opt_barriers=True, world=8)
    fake_stream, _ = _mock_cuda_streams(monkeypatch)
    state = object.__new__(sp_mod._SPState)
    state.world = 8
    state.rank = 0
    state.dev = torch.device("cpu")
    state.comm = comm
    state.side = fake_stream
    state.ctas = 112
    state.ctas_overlap = 56

    R, H = 16, 128
    rows = R * 8
    C = rows // 2
    state.rs_pipelined(rows, H, lambda j: torch.zeros((C, H), dtype=torch.bfloat16))
    rs_launches = [
        (op, grid)
        for op, grid, *_ in log.launches
        if op in ("_push_rs_rows_fast", "_push_sum_rs_fast")
    ]
    assert rs_launches[0] == ("_push_rs_rows_fast", (56,))
    # Chunk 1 runs 112 push CTAs + S sum CTAs (S = min(64, n_sum)).
    assert rs_launches[1][0] == "_push_sum_rs_fast"
    assert rs_launches[1][1][0] > 112

    # Pipelined AG (chunked=True): chunk 0 gets 112 remote CTAs, chunk 1 gets 56.
    log.launches.clear()
    x_own = torch.zeros((R, H), dtype=torch.bfloat16)
    _, evs = state.ag_async(x_own, "x", chunked=True)
    assert len(evs) == 2
    pull_ctas = [
        args[11] for op, _grid, args, _kw in log.launches if op == "_pull_ag_rows_fast"
    ]
    assert pull_ctas == [112, 56]

    # Unpipelined ag(): single ag_pull_all launch at 112 remote CTAs.
    log.launches.clear()
    out = state.ag(x_own, "r")
    assert out.shape == (rows, H)
    pull_ctas = [
        args[11] for op, _grid, args, _kw in log.launches if op == "_pull_ag_rows_fast"
    ]
    assert pull_ctas == [112]


@pytest.mark.parametrize("world", [2, 4, 8])
def test_wave15c_skip_self_peer_mapping_and_block_cyclic_indexing(
    monkeypatch: pytest.MonkeyPatch, world: int
) -> None:
    """Verify remote-peer CTA assignment skips `o == rank` with exact load
    balance, `CW=448` boundary never straddles a 16B vector, `rs_chunk` tail
    split passes exact local row slices, and unified block-cyclic pull produces
    exact token order for both unsplit and chunked pulls."""
    ctas = spc.ctas_for_world(sp_mod._CTAS_OVERLAP, world)
    peers = world - 1
    assert ctas % peers == 0
    for rank in range(world):
        counts = {p: 0 for p in range(world)}
        for pid in range(ctas):
            o = (rank + 1 + (pid % peers)) % world
            counts[o] += 1
        assert counts[rank] == 0
        for o in range(world):
            if o != rank:
                assert counts[o] == ctas // peers

    # CW = 448 (BC = 512): every 16-byte (8 bf16) lane group is wholly in or out.
    cw, bc = 448, 512
    assert cw % 16 == 0
    for lane_base in range(0, bc, 8):
        in_bounds = [c < cw for c in range(lane_base, lane_base + 8)]
        assert all(in_bounds) or not any(in_bounds)

    # Unified block-cyclic pull indexing: verify exact token order 0..T-1.
    k = 2
    Cr = 16  # multiple of BR=8
    R = k * Cr
    T = R * world
    full_tokens = torch.arange(T, dtype=torch.int64)
    # Build each rank's local block-cyclic shard [R].
    shards = []
    for r in range(world):
        parts = [
            full_tokens[(j * world + r) * Cr : (j * world + r + 1) * Cr]
            for j in range(k)
        ]
        shards.append(torch.cat(parts, dim=0))

    def _sim_pull(src0: int, n_rows: int, out: torch.Tensor) -> None:
        for o in range(world):
            for rt in range(n_rows // spc.BR):
                r_local0 = src0 + rt * spc.BR
                chunk_j = r_local0 // Cr
                row_in_chunk = r_local0 % Cr
                dst0 = (chunk_j * world + o) * Cr + row_in_chunk
                out[dst0 : dst0 + spc.BR] = shards[o][r_local0 : r_local0 + spc.BR]

    out_unsplit = torch.full((T,), -1, dtype=torch.int64)
    _sim_pull(0, R, out_unsplit)
    assert torch.equal(out_unsplit, full_tokens)

    out_chunked = torch.full((T,), -1, dtype=torch.int64)
    _sim_pull(0, Cr, out_chunked)
    _sim_pull(Cr, Cr, out_chunked)
    assert torch.equal(out_chunked, full_tokens)

    # Verify rs_chunk tail-split (Cr = 768 >= _TAIL_MIN_CR) local-row offsets & cleanup.
    if world == 8:
        Cr_big = spc._TAIL_MIN_CR
        R_big = 2 * Cr_big
        T_big = R_big * world
        C_big = T_big // 2
        comm, log = _make_collectives(
            monkeypatch,
            opt_barriers=True,
            rank=3,
            world=8,
            max_rows=T_big,
            max_width=64,
        )
        p0 = torch.zeros((C_big, 64), dtype=torch.bfloat16)
        p1 = torch.zeros((C_big - 5, 64), dtype=torch.bfloat16)
        out_big = torch.zeros((R_big, 64), dtype=torch.bfloat16)
        comm.rs_chunk(p0, "p", 56, 0, 2, R_big, out_big)
        assert comm._pending_local.get("p") is p0
        comm.rs_chunk(p1, "p", 112, 1, 2, R_big, out_big)
        assert "p" not in comm._pending_local
        # Expect: chunk0 _push_rs_rows_fast, chunk1 head _push_sum_rs_fast
        # (summing p0), chunk1 tail _push_sum_rs_fast (p1 head), final _sum_slots.
        ops = [op for op, *_ in log.launches]
        assert ops == [
            "_push_rs_rows_fast",
            "_push_sum_rs_fast",
            "_push_sum_rs_fast",
            "_sum_slots",
        ]
        # Verify p0 was passed as sum_local_ptr for chunk 0 sum, and p1 for head & tail.
        t_tail = (Cr_big // spc._TAIL_DIV) // spc.BR * spc.BR
        h_head = Cr_big - t_tail
        head_args = log.launches[1][2]
        assert head_args[10] is p0
        assert head_args[12] == 3 * Cr_big
        assert head_args[13] == C_big
        assert log.launches[1][3]["RANK"] == 3
        tail_args = log.launches[2][2]
        assert tail_args[10] is p1
        assert tail_args[12] == 3 * Cr_big
        assert tail_args[13] == C_big - 5
        assert log.launches[2][3]["RANK"] == 3
        final_args = log.launches[3][2]
        assert final_args[1] is p1
        assert final_args[3] == 3 * Cr_big + h_head
        assert final_args[4] == C_big - 5
        assert log.launches[3][3]["RANK"] == 3


def test_wave15c_fused_shared_down_up_math_and_weight_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `[act, lat_norm] @ [W_down, W_up]^T == act @ W_down^T + lat_norm @ W_up^T`
    with no redundant `_k3_sp_up_proj`, in-place reload refresh, and fallback
    when down_proj is quantized or batch-invariant."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    torch.manual_seed(0)
    world, rank = 4, 1
    T, H, K_down, L_full = 16, 64, 24, 32
    cw = L_full // world
    eps = 1e-6

    w_down = torch.randn((H, K_down), dtype=torch.bfloat16) * 0.1
    w_up_full = torch.randn((H, L_full), dtype=torch.bfloat16) * 0.1
    norm_w_full = torch.randn((L_full,), dtype=torch.bfloat16) * 0.5 + 1.0

    tp_mock = SimpleNamespace(all_gather=lambda t, dim=0: w_up_full)
    sp = SimpleNamespace(tp=tp_mock, rank=rank, world=world)
    down_proj = SimpleNamespace(
        quant_method=object.__new__(UnquantizedLinearMethod),
        weight=w_down.clone(),
        bias=None,
    )
    mlp = SimpleNamespace(down_proj=down_proj)
    up_proj = SimpleNamespace(weight=w_up_full[: H // world].clone())
    norm = SimpleNamespace(weight=norm_w_full.clone(), variance_epsilon=eps)
    runner = SimpleNamespace(
        routed_output_transform=SimpleNamespace(up_proj=up_proj, norm=norm)
    )

    monkeypatch.setattr(sp_mod.envs, "VLLM_BATCH_INVARIANT", False)
    down_up, norm_w, up_only = sp_mod._down_up_weights(sp, runner, mlp)
    assert down_up is not None
    assert up_only is None
    assert runner._k3_sp_up_proj is None
    assert down_up.shape == (H, K_down + cw)
    assert norm_w.shape == (cw,)

    act = torch.randn((T, K_down), dtype=torch.bfloat16) * 0.2
    lat_cols = torch.randn((T, cw), dtype=torch.bfloat16) * 0.2
    ss = torch.rand((T,), dtype=torch.float32) + 0.5

    fused_in = sp_mod._fused_norm_cols_concat(act, lat_cols, ss, norm_w, L_full, eps)
    out_fused = sp_mod._bf16_mm(fused_in, down_up)

    rs = torch.rsqrt(ss / L_full + eps)
    lat_norm_ref = (lat_cols.float() * rs[:, None] * norm_w.float()[None, :]).to(
        torch.bfloat16
    )
    up_cols = w_up_full[:, rank * cw : (rank + 1) * cw]
    out_ref = F.linear(act, down_proj.weight) + F.linear(lat_norm_ref, up_cols)
    torch.testing.assert_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)

    # In-place weight reload must refresh cached fused weight without reallocating.
    old_ptr = down_up.data_ptr()
    down_proj.weight.copy_(torch.randn_like(down_proj.weight) * 0.1)
    down_up2, _, _ = sp_mod._down_up_weights(sp, runner, mlp)
    assert down_up2 is down_up
    assert down_up2.data_ptr() == old_ptr
    out_fused2 = sp_mod._bf16_mm(fused_in, down_up2)
    out_ref2 = F.linear(act, down_proj.weight) + F.linear(lat_norm_ref, up_cols)
    torch.testing.assert_close(out_fused2, out_ref2, atol=2e-2, rtol=2e-2)

    # Quantized down_proj falls back to unfused up_only path.
    class _FakeQuantMethod:
        pass

    down_proj.quant_method = _FakeQuantMethod()
    down_up3, _, up_only3 = sp_mod._down_up_weights(sp, runner, mlp)
    assert down_up3 is None
    assert up_only3 is not None
    assert torch.equal(up_only3, up_cols)


def test_wave15c_kda_input_proj_pipeline_and_tgemm_unbypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify KDA `in_proj_qkvgfab` pipeline selection (leaving MLA serial),
    chunked forward equivalence (including empty tail chunk waiting on all
    events), and `_bf16_mm` routing through `rocm_unquantized_gemm_impl`."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    monkeypatch.setattr(sp_mod.envs, "VLLM_BATCH_INVARIANT", False)

    def _make_linear(out_dim: int, in_dim: int) -> Any:
        return SimpleNamespace(
            quant_method=object.__new__(UnquantizedLinearMethod),
            weight=torch.randn((out_dim, in_dim), dtype=torch.bfloat16) * 0.1,
            bias=None,
            return_bias=True,
        )

    # 1. KDA `in_proj_qkvgfab` is pipelined; MLA `fused_qkv_a_proj` stays unsplit.
    kda_lin = _make_linear(48, 32)
    kda_attn = SimpleNamespace(in_proj_qkvgfab=kda_lin)
    assert sp_mod._input_proj(kda_attn) is kda_lin

    mla_lin = _make_linear(40, 32)
    mla_attn = SimpleNamespace(fused_qkv_a_proj=mla_lin)
    assert sp_mod._input_proj(mla_attn) is None

    # 2. Pipelined chunk execution matches full F.linear across full, partial, and
    #    single-chunk-active T while always waiting on ALL events.
    _, recorded = _mock_cuda_streams(monkeypatch)
    evs = [object(), object()]
    rows = 32  # C = 16
    for T in (32, 24, 10):
        recorded.clear()
        x = torch.randn((T, 32), dtype=torch.bfloat16)
        fn = sp_mod._pipelined_input_proj(kda_lin, evs, rows)
        out, bias = fn(x)
        assert bias is None
        assert recorded.count("wait_event") == 2
        torch.testing.assert_close(
            out, F.linear(x, kda_lin.weight), atol=1e-2, rtol=1e-2
        )

    # 3. Verify `_bf16_mm` routes through `rocm_unquantized_gemm_impl` on ROCm CUDA.
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _fake_rocm_gemm(
        x_in: torch.Tensor, w_in: torch.Tensor, bias_in: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert bias_in is None
        calls.append((tuple(x_in.shape), tuple(w_in.shape)))
        return F.linear(x_in, w_in)

    monkeypatch.setattr(sp_mod, "rocm_unquantized_gemm_impl", _fake_rocm_gemm)
    monkeypatch.setattr(sp_mod.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    x_probe = torch.randn((8, 32), dtype=torch.bfloat16)
    res = sp_mod._bf16_mm(x_probe, kda_lin.weight)
    assert calls == [((8, 32), (48, 32))]
    torch.testing.assert_close(res, F.linear(x_probe, kda_lin.weight))
