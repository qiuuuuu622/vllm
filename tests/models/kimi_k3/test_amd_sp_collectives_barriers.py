# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Kimi-K3 AMD SP prefill barrier reduction & safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

from vllm.models.kimi_k3.amd.ops import sp_collectives as spc


@dataclass
class _EventLog:
    barriers: list[tuple[str, int]] = field(default_factory=list)
    ops: list[tuple[str, str]] = field(default_factory=list)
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
        log: _EventLog,
    ) -> None:
        self.t = torch.zeros(cap, dtype=dtype, device=dev)
        self.h = _FakeHandle(name, log)
        self.ptrs = torch.zeros(8, dtype=torch.int64, device=dev)
        self.a32 = torch.zeros(8, dtype=torch.int64, device=dev)


class _StubKernel:
    def __init__(self, op_name: str, log: _EventLog) -> None:
        self._op_name = op_name
        self._log = log

    def __getitem__(self, _grid: Any):
        def _launch(*_args: Any, **_kwargs: Any) -> None:
            self._log.ops.append((self._op_name, ""))

        return _launch


def _make_collectives(
    monkeypatch: pytest.MonkeyPatch,
    *,
    opt_barriers: bool,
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
        "_pull_ag_rows",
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
        rank=0,
        world=8,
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
            b = _FakeBuf(cap, dtype, comm.dev, comm.group_name, name=name, log=log)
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


def _run_kimi_k31_step(
    comm: spc.SPCollectives,
    *,
    num_moe_layers: int = 92,
    num_aux_ags: int = 5,
) -> None:
    """Replay the exact collective schedule of one Kimi-K3.1 93-layer SP step."""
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


def test_opt_barriers_env_and_sp_state_ag_pair_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `VLLM_K3_SP_PREFILL_OPT_BARRIERS` env parsing and `_SPState.ag`
    fusing `QuantizedActivation` into `ag_pair_async` when enabled."""
    from contextlib import nullcontext

    from vllm import envs
    from vllm.models.kimi_k3.amd import sequence_parallel as sp_mod

    monkeypatch.delenv("VLLM_K3_SP_PREFILL_OPT_BARRIERS", raising=False)
    assert envs.VLLM_K3_SP_PREFILL_OPT_BARRIERS is True
    monkeypatch.setenv("VLLM_K3_SP_PREFILL_OPT_BARRIERS", "0")
    assert envs.VLLM_K3_SP_PREFILL_OPT_BARRIERS is False

    # Exercise `_SPState.ag_pair_async` on CPU with mocked CUDA stream/event.
    comm, log = _make_collectives(monkeypatch, opt_barriers=True)
    recorded_events: list[str] = []

    class _FakeStream:
        def wait_stream(self, _other: Any) -> None:
            recorded_events.append("wait_stream")

        def wait_event(self, _ev: Any) -> None:
            recorded_events.append("wait_event")

    class _FakeEvent:
        def record(self, _stream: Any = None) -> None:
            recorded_events.append("record_event")

    fake_stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_kw: fake_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)

    state = object.__new__(sp_mod._SPState)
    state.world = 8
    state.rank = 0
    state.dev = torch.device("cpu")
    state.comm = comm
    state.side = fake_stream  # type: ignore[assignment]

    x1 = torch.zeros((16, 64), dtype=torch.bfloat16)
    x2 = torch.zeros((16, 128), dtype=torch.bfloat16)
    # Warm up both buffers once so they exist.
    state.ag_pair_async(x1, "r", 32, x2, "x", 16, max_width1=64)
    # Issue an intervening barrier on "p" so both "r" and "x" are quiescent.
    comm.ag_stage(x2, "p")
    log.barriers.clear()

    out1, evs1, out2, evs2 = state.ag_pair_async(
        x1, "r", 32, x2, "x", 16, max_width1=64
    )
    assert out1.shape == (128, 64)
    assert out2.shape == (128, 128)
    assert len(evs1) == sp_mod._CHUNKS
    assert len(evs2) == sp_mod._CHUNKS
    # Both buffers staged behind ONE shared barrier!
    assert len(log.barriers) == 1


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
    comm.rs_chunk(chunk, "p", 32, 0, 2, R, out)
    comm.rs_chunk(chunk, "p", 32, 1, 2, R, out)
    assert len(log.barriers) == 3

    # Intervening AG on "x" clears "p" quiescence -> next rs_chunk uses 2 barriers.
    comm.ag_stage(x, "x")
    log.barriers.clear()
    comm.rs_chunk(chunk, "p", 32, 0, 2, R, out)
    comm.rs_chunk(chunk, "p", 32, 1, 2, R, out)
    assert len(log.barriers) == 2
    assert "p" in comm._last

    # Stream switch must clear `_last` and force pre-barrier on next rs_chunk.
    log.stream_id = 99
    log.barriers.clear()
    comm.rs_chunk(chunk, "p", 32, 0, 2, R, out)
    comm.rs_chunk(chunk, "p", 32, 1, 2, R, out)
    assert len(log.barriers) == 3
