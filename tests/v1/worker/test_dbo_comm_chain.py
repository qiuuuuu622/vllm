# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DBO comm-stream boundary chaining (issue #126)."""

import threading
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

import vllm.v1.worker.ubatching as ubatching
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)


class _FakeEvent:
    def __init__(self):
        self.records: list[object] = []

    def record(self, stream):
        self.records.append(stream)


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.waits: list[_FakeEvent] = []

    def wait_event(self, event):
        self.waits.append(event)

    def __repr__(self) -> str:
        return f"Stream({self.name})"


def _run_two_ubatches(monkeypatch, schedule: str, worker_fn):
    compute_stream = _FakeStream("compute")
    comm_stream = _FakeStream("comm")
    stream_state = {"cur": compute_stream}

    monkeypatch.setattr(ubatching, "current_stream", lambda: stream_state["cur"])
    monkeypatch.setattr(
        torch.cuda,
        "set_stream",
        lambda s: stream_state.__setitem__("cur", s),
    )
    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    ready = threading.Barrier(3)
    ctxs = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=compute_stream,
        comm_stream=comm_stream,
        forward_contexts=cast(Any, [SimpleNamespace(id=0), SimpleNamespace(id=1)]),
        ready_barrier=ready,
        schedule=schedule,
    )

    errors: list[BaseException] = []
    traces: dict[int, list[tuple[str, str]]] = {0: [], 1: []}

    def _entry(ctx):
        try:
            with ctx:
                worker_fn(ctx.id, stream_state, traces[ctx.id])
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_entry, args=(c,)) for c in ctxs]
    for t in threads:
        t.start()
    ready.wait()
    ctxs[0].cpu_wait_event.set()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), "DBO microbatch thread deadlocked"
    if errors:
        raise errors[0]
    return ctxs, traces


def test_comm_chain_collapses_rs_boundary_ag_to_single_yield(monkeypatch):
    """Chained [Attn_RS -> mHC -> MoE_Dispatch_AG] takes 1 yield instead of 2."""

    def _run_layer(ub_id, stream_state, log):
        # Attention compute on compute_stream
        log.append(("attn_compute", stream_state["cur"].name))

        # Boundary A: Attn_RS -> mHC -> MoE_Dispatch_AG
        ubatching.dbo_begin_comm_chain()
        ubatching.dbo_switch_to_comm_sync("all-reduce-overlap")
        log.append(("attn_rs", stream_state["cur"].name))
        ubatching.dbo_resume_compute("all-reduce-overlap")

        log.append(("mhc_boundary", stream_state["cur"].name))

        ubatching.dbo_switch_to_comm_sync("all-reduce-overlap")
        log.append(("moe_dispatch_ag", stream_state["cur"].name))
        ubatching.dbo_end_comm_chain()

        # MoE compute on compute_stream
        log.append(("moe_compute", stream_state["cur"].name))

        # Boundary B: arm finalize -> MoE_Combine_RS -> next mHC -> next KDA_AG
        ubatching.dbo_arm_finalize_comm_chain(True)
        assert ubatching.dbo_consume_finalize_comm_chain() is True
        ubatching.dbo_begin_comm_chain()
        ubatching.dbo_switch_to_comm_sync("all-reduce-overlap")
        log.append(("moe_combine_rs", stream_state["cur"].name))
        ubatching.dbo_resume_compute("all-reduce-overlap")

        log.append(("next_mhc_quant", stream_state["cur"].name))

        ubatching.dbo_switch_to_comm_sync("all-reduce-overlap")
        log.append(("next_attn_ag", stream_state["cur"].name))
        ubatching.dbo_end_comm_chain()

        log.append(("next_attn_compute", stream_state["cur"].name))

    ctxs, traces = _run_two_ubatches(monkeypatch, "all-reduce-overlap", _run_layer)

    # 2 chained boundaries = exactly 2 yields per ubatch (vs 4 unchained).
    assert ctxs[0].num_yields == 2
    assert ctxs[1].num_yields == 2

    expected = [
        ("attn_compute", "compute"),
        ("attn_rs", "comm"),
        ("mhc_boundary", "comm"),
        ("moe_dispatch_ag", "comm"),
        ("moe_compute", "compute"),
        ("moe_combine_rs", "comm"),
        ("next_mhc_quant", "comm"),
        ("next_attn_ag", "comm"),
        ("next_attn_compute", "compute"),
    ]
    assert traces[0] == expected
    assert traces[1] == expected


def test_comm_chain_is_noop_for_non_all_reduce_overlap_schedule(monkeypatch):
    def _run(ub_id, stream_state, log):
        ubatching.dbo_begin_comm_chain()
        assert ubatching.dbo_in_comm_chain() is False
        ubatching.dbo_arm_finalize_comm_chain(True)
        assert ubatching.dbo_consume_finalize_comm_chain() is False
        ubatching.dbo_end_comm_chain()
        log.append(("done", stream_state["cur"].name))

    ctxs, traces = _run_two_ubatches(monkeypatch, "dispatch-combine-overlap", _run)
    assert ctxs[0].num_yields == 0
    assert ctxs[1].num_yields == 0
    assert traces[0] == [("done", "compute")]


def test_naive_dp_ep_comm_region_chains_prepare_and_finalize(monkeypatch):
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(is_sequence_parallel=True)
    assert pf.supports_comm_chain() is True

    def _run(ub_id, stream_state, log):
        # Open Boundary A before Attn RS, then close in prepare's _comm_region.
        ubatching.dbo_begin_comm_chain()
        ubatching.dbo_switch_to_comm_sync("all-reduce-overlap")
        log.append(("attn_rs", stream_state["cur"].name))
        ubatching.dbo_resume_compute("all-reduce-overlap")

        in_chain = ubatching.dbo_in_comm_chain()
        assert in_chain is True
        try:
            with pf._comm_region():
                log.append(("dispatch", stream_state["cur"].name))
        finally:
            if in_chain:
                ubatching.dbo_end_comm_chain()

        log.append(("moe_compute", stream_state["cur"].name))

        # Arm Boundary B before finalize, close after next layer AG.
        ubatching.dbo_arm_finalize_comm_chain(True)
        if ubatching.dbo_consume_finalize_comm_chain():
            ubatching.dbo_begin_comm_chain()
        with pf._comm_region():
            log.append(("combine", stream_state["cur"].name))
        log.append(("post_combine", stream_state["cur"].name))
        ubatching.dbo_end_comm_chain()
        log.append(("after_chain", stream_state["cur"].name))

    ctxs, traces = _run_two_ubatches(monkeypatch, "all-reduce-overlap", _run)
    assert ctxs[0].num_yields == 2
    assert ctxs[1].num_yields == 2
    expected = [
        ("attn_rs", "comm"),
        ("dispatch", "comm"),
        ("moe_compute", "compute"),
        ("combine", "comm"),
        ("post_combine", "comm"),
        ("after_chain", "compute"),
    ]
    assert traces[0] == expected
    assert traces[1] == expected


def test_shared_experts_is_output_ready_tracks_per_ubatch_slot(monkeypatch):
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.runner.shared_experts.aux_stream",
        lambda: None,
    )
    moe_cfg = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            enable_eplb=False,
            all2all_backend="allgather_reducescatter",
            use_fi_nvl_two_sided_kernels=False,
        )
    )
    se = SharedExperts(
        layer=lambda x: x * 2,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: False,
    )
    assert se.is_output_ready is False
    x = torch.ones(4, 8)
    se(x, SharedExpertsOrder.NO_OVERLAP)
    assert se.is_output_ready is True
    out = se.output
    assert torch.equal(out, x * 2)
    assert se.is_output_ready is False


def test_comm_chain_resets_state_on_exception(monkeypatch):
    def _failing_worker(ub_id, stream_state, log):
        if ub_id == 0:
            ubatching.dbo_begin_comm_chain()
            ubatching.dbo_arm_finalize_comm_chain(True)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _run_two_ubatches(monkeypatch, "all-reduce-overlap", _failing_worker)

    assert ubatching.dbo_in_comm_chain() is False
    assert ubatching.dbo_consume_finalize_comm_chain() is False


def test_comm_chain_pins_inputs_and_outputs_across_streams(monkeypatch):
    import weakref

    in_alive_during_chain: list[bool] = []
    in_alive_after_end: list[bool] = []
    out_alive_during_compute: list[bool] = []
    out_alive_after_next_comm: list[bool] = []

    class _Sentinel:
        pass

    def _run(ub_id, stream_state, log):
        inp = _Sentinel()
        inp_ref = weakref.ref(inp)
        ubatching.dbo_begin_comm_chain()
        ubatching.dbo_comm_chain_keep_inputs(inp)
        ubatching.dbo_switch_to_comm_sync("all-reduce-overlap")
        del inp
        in_alive_during_chain.append(inp_ref() is not None)

        out = _Sentinel()
        out_ref = weakref.ref(out)
        ubatching.dbo_comm_chain_keep_outputs(out)
        ubatching.dbo_end_comm_chain()
        in_alive_after_end.append(inp_ref() is None)

        del out
        out_alive_during_compute.append(out_ref() is not None)

        # Next switch_to_comm_sync waits on compute_done and releases prior outputs.
        ubatching.dbo_comm_handoff(lambda: None)
        out_alive_after_next_comm.append(out_ref() is None)

    _run_two_ubatches(monkeypatch, "all-reduce-overlap", _run)
    assert in_alive_during_chain == [True, True]
    assert in_alive_after_end == [True, True]
    assert out_alive_during_compute == [True, True]
    assert out_alive_after_next_comm == [True, True]
