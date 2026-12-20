# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/mock unit tests for Wave 10 Kimi-K3.1 deferred last-chunk RDMA combine.

Note: These tests validate control flow, event-ordering invariants, allocator
``record_stream`` lifetime guards, exception/OOM cleanup, and CPU mock-tensor
row-split equivalence. Real GPU throughput and accuracy verification require
paired A/B benchmarks on hardware (e.g. SM120 PRO 6000) comparing
``VLLM_KIMI_K3_DEFER_LAST_COMBINE=0`` vs ``1`` vs ``2``.

Covers:
1. Opt-in env ``VLLM_KIMI_K3_DEFER_LAST_COMBINE`` registration (default 0) in
   ``vllm/envs.py`` and ``vllm/envs_compile_factors.py``.
2. ``FlashInferRdmaPrepareAndFinalize.run_chunk_pipeline`` separate-shared
   ``defer_last_combine`` gating, GreenCtx ``run_shared_on_moe_stream``
   ``record_stream(se_out, compute_stream)`` lifetime protection, and
   ``abort_pending_chunk_combine`` comm-only exception cleanup.
3. ``MoERunner._can_defer_chunk_combine_separate_shared`` (including
   ``in_piecewise_cudagraph()`` and ``in_cudagraph_capture_warmup()``) and
   ``_apply_quant_method`` ``chunk_defer_pf`` propagation + ``finally`` cleanup.
4. Reachability through the real ``_maybe_pad_hidden_states`` (which returns
   ``pre=None, post=7168`` for Kimi-K3.1 latent MoE) into both Mode 1 (Phase 1
   only, joining inside ``MoERunner``) and Mode 2 (Phase 1 + Phase 2 with
   zero-``torch.cat`` preallocated ``out=``), NaN-poisoned tail race detection,
   and exact reference equivalence across scaling, block-write, and final-layer
   boundaries.
5. Safety fallbacks: ``ready_rows == 0`` / ``M``, Phase 1 & Phase 2 ``<256``
   short-head/short-tail guards, SM100 native ``kimi_k3_attn_res`` preservation,
   DeepSeek-V4.1 isolation (``_defer_chunk_combine_separate_shared_mode == 0``),
   real post-xform truncation flush, exception/OOM unwinding (including
   ``new_empty`` OOM after ``pop_pending_chunk_combine`` without launching tail
   GEMMs), aux-hidden capture flush, and ``CUDAGraphMode.NONE`` layer wiring.
"""

from __future__ import annotations

import ast
import contextlib
import os
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]


class _FakeCompilationMode(Enum):
    NONE = 0
    VLLM_COMPILE = 3


class _FakeCUDAGraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


def _extract_top_level(rel_path: str, names: tuple[str, ...], ns: dict[str, Any]):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    wanted = set(names)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            snippet = ast.get_source_segment(src, node)
            assert snippet is not None
            exec(compile(snippet, str(src_path), "exec"), ns)
    return {name: ns[name] for name in names}


def _extract_method(
    rel_path: str, class_name: str, method_name: str, ns: dict[str, Any]
):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == class_name
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    lines = snippet.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    dedented = "\n".join(line[indent:] for line in lines)
    exec(compile(dedented, str(src_path), "exec"), ns)
    return ns[method_name]


@dataclass(slots=True)
class _PendingChunkCombine:
    tensor_data_ptr: int
    ready_rows: int
    done_event: Any
    keepalive: tuple[Any, ...]


def _make_pending_runtime():
    """Isolated copy of flashinfer_rdma's thread-local PendingChunkCombine API."""
    tls = threading.local()

    def has_pending() -> bool:
        return getattr(tls, "pending", None) is not None

    def wait_pending(pending: _PendingChunkCombine) -> None:
        ev = pending.done_event
        if ev is None:
            return
        wait_fn = getattr(ev, "wait", None)
        if callable(wait_fn):
            wait_fn()

    def flush_pending() -> None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return
        tls.pending = None
        wait_pending(pending)

    def abort_pending() -> None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return
        tls.pending = None
        ev = pending.done_event
        abort_fn = getattr(ev, "abort_wait", None)
        if callable(abort_fn):
            abort_fn()
        else:
            wait_pending(pending)

    def register_pending(pending: _PendingChunkCombine) -> None:
        flush_pending()
        tls.pending = pending

    def pop_pending(tensor: torch.Tensor) -> _PendingChunkCombine | None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return None
        tls.pending = None
        if tensor.data_ptr() == pending.tensor_data_ptr:
            return pending
        wait_pending(pending)
        return None

    return SimpleNamespace(
        tls=tls,
        PendingChunkCombine=_PendingChunkCombine,
        has_pending_chunk_combine=has_pending,
        wait_pending_chunk_combine=wait_pending,
        flush_pending_chunk_combine=flush_pending,
        abort_pending_chunk_combine=abort_pending,
        register_pending_chunk_combine=register_pending,
        pop_pending_chunk_combine=pop_pending,
    )


def _reference_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure row-independent PyTorch reference matching `_attn_res_kernel`."""
    updated = prefix.float()
    if delta is not None:
        updated = (updated + delta.float()).to(prefix.dtype).float()
        prefix.copy_(updated.to(prefix.dtype))
    if block_write_idx >= 0:
        blocks[:, block_write_idx, :].copy_(updated.to(blocks.dtype))
    if num_blocks == 0:
        mixed = updated
    else:
        w = norm_weight.float() * qk_weight.float()
        sources = [blocks[:, b, :].float() for b in range(num_blocks)] + [updated]
        logits = []
        for s in sources:
            rstd = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
            logits.append(((s * rstd) * w).sum(dim=-1, keepdim=True))
        weights = torch.softmax(torch.cat(logits, dim=-1), dim=-1)
        mixed = sum(weights[:, i : i + 1] * s for i, s in enumerate(sources))
    if output_norm_weight is not None:
        rstd = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + output_norm_eps)
        mixed = (mixed * rstd) * output_norm_weight.float()
    res = mixed.to(prefix.dtype)
    if out is not None:
        assert out.shape == res.shape
        out.copy_(res)
        return out
    return res


# ---------------------------------------------------------------------------
# 1. Opt-in env registration & real flashinfer_rdma abort helper
# ---------------------------------------------------------------------------


def test_env_flag_registered_default_off_and_in_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
):
    """P1-10: VLLM_KIMI_K3_DEFER_LAST_COMBINE must be opt-in (default 0) and
    registered in both `vllm/envs.py` and `vllm/envs_compile_factors.py`."""
    envs_src = (_VLLM_ROOT / "vllm/envs.py").read_text()
    cf_src = (_VLLM_ROOT / "vllm/envs_compile_factors.py").read_text()
    assert "VLLM_KIMI_K3_DEFER_LAST_COMBINE: int = 0" in envs_src
    assert '"VLLM_KIMI_K3_DEFER_LAST_COMBINE":' in cf_src

    tree = ast.parse(envs_src)
    env_dict_node = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "environment_variables"
    )
    assert isinstance(env_dict_node, ast.Dict)
    val_node = next(
        v
        for k, v in zip(env_dict_node.keys, env_dict_node.values)
        if isinstance(k, ast.Constant) and k.value == "VLLM_KIMI_K3_DEFER_LAST_COMBINE"
    )
    fn = eval(compile(ast.Expression(val_node), "envs.py", "eval"), {"os": os})
    monkeypatch.delenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", raising=False)
    assert fn() == 0
    monkeypatch.setenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", "")
    assert fn() == 0
    monkeypatch.setenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", "1")
    assert fn() == 1
    monkeypatch.setenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", "2")
    assert fn() == 2


def test_real_abort_pending_chunk_combine_uses_abort_wait_without_tail_compute():
    """Real `flashinfer_rdma.abort_pending_chunk_combine` clears TLS and runs
    comm-only `abort_wait()` instead of launching tail compute."""
    tls = threading.local()
    calls: list[str] = []

    rdma_ns: dict[str, Any] = {
        "PendingChunkCombine": _PendingChunkCombine,
        "_PENDING_CHUNK_COMBINE": tls,
        "wait_pending_chunk_combine": lambda p: calls.append(
            f"wait:{p.tensor_data_ptr}"
        ),
    }
    _extract_top_level(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        ("abort_pending_chunk_combine",),
        rdma_ns,
    )
    abort_fn = rdma_ns["abort_pending_chunk_combine"]

    # Case A: done_event implements abort_wait -> uses abort_wait only.
    ev_with_abort = SimpleNamespace(
        wait=lambda: calls.append("wait_with_gemm"),
        abort_wait=lambda: calls.append("abort_comm_only"),
    )
    tls.pending = _PendingChunkCombine(101, 256, ev_with_abort, ())
    abort_fn()
    assert tls.pending is None
    assert calls == ["abort_comm_only"]

    # Case B: raw event without abort_wait -> falls back to wait_pending_chunk_combine.
    calls.clear()
    tls.pending = _PendingChunkCombine(202, 256, SimpleNamespace(), ())
    abort_fn()
    assert tls.pending is None
    assert calls == ["wait:202"]


def test_p1_11_pop_data_ptr_exception_and_wait_comm_retry_never_orphan_rdma():
    """P1-11 fault injection:
    1. If `tensor.data_ptr()` raises inside real `pop_pending_chunk_combine`,
       TLS is cleared AND the underlying RDMA event is waited via
       `abort_wait()` (no tail GEMM, no orphaned pending).
    2. If `_DeferredRoutedTailEvent.wait()` fails during `_wait_comm()`,
       `_pending` is NOT discarded so subsequent `abort_wait()` can still
       complete comm wait without launching tail GEMM."""
    tls = threading.local()
    calls: list[str] = []

    rdma_ns: dict[str, Any] = {
        "torch": torch,
        "PendingChunkCombine": _PendingChunkCombine,
        "_PENDING_CHUNK_COMBINE": tls,
        "wait_pending_chunk_combine": lambda p: calls.append(
            f"wait:{p.tensor_data_ptr}"
        ),
    }
    _extract_top_level(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        ("abort_pending_chunk_combine", "pop_pending_chunk_combine"),
        rdma_ns,
    )
    pop_fn = rdma_ns["pop_pending_chunk_combine"]

    # Case 1: tensor.data_ptr() raises -> abort_pending_chunk_combine runs.
    ev = SimpleNamespace(
        wait=lambda: calls.append("TAIL_GEMM_MUST_NOT_RUN"),
        abort_wait=lambda: calls.append("abort_comm_only"),
    )
    tls.pending = _PendingChunkCombine(303, 256, ev, ())

    class _BoomPtrTensor:
        def data_ptr(self) -> int:
            raise RuntimeError("data_ptr boom")

    with pytest.raises(RuntimeError, match="data_ptr boom"):
        pop_fn(_BoomPtrTensor())
    assert tls.pending is None
    assert calls == ["abort_comm_only"]

    # Case 2: _DeferredRoutedTailEvent._wait_comm() fails once -> abort_wait retries.
    rt = _make_pending_runtime()
    attempts = [0]
    tail_calls: list[str] = []

    def _flaky_wait() -> None:
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("transient comm wait failure")

    h = _build_phase12_helpers(rt, _reference_attn_res)
    raw = rt.PendingChunkCombine(
        tensor_data_ptr=404,
        ready_rows=256,
        done_event=SimpleNamespace(wait=_flaky_wait),
        keepalive=(),
    )
    tail_ev = h.DeferredRoutedTailEvent(
        raw, lambda: tail_calls.append("TAIL_GEMM_MUST_NOT_RUN")
    )
    with pytest.raises(RuntimeError, match="transient comm wait failure"):
        tail_ev.wait()
    assert attempts == [1]
    assert tail_calls == []
    # Comm was NOT marked done yet, so abort_wait retries & succeeds cleanly.
    tail_ev.abort_wait()
    assert attempts == [2]
    assert tail_calls == []
    # Further wait/abort calls are no-ops.
    tail_ev.wait()
    tail_ev.abort_wait()
    assert attempts == [2]
    assert tail_calls == []


# ---------------------------------------------------------------------------
# 2. flashinfer_rdma.run_chunk_pipeline separate-shared deferral + GreenCtx
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("allow_separate", "overlap_tail", "defer_env", "use_green", "expect_deferred"),
    [
        (False, False, True, False, False),
        (True, False, True, False, True),
        (True, False, True, True, True),
        (True, True, True, False, False),
        (True, False, False, False, False),
    ],
)
def test_run_chunk_pipeline_separate_shared_defer_gating_and_greenctx_record_stream(
    allow_separate: bool,
    overlap_tail: bool,
    defer_env: bool,
    use_green: bool,
    expect_deferred: bool,
):
    timeline: list[str] = []
    active_stream = ["compute"]
    registered: list[Any] = []
    recorded_streams: list[tuple[int, str]] = []

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev: Any) -> None:
            timeline.append(f"wait({self.name}<-{ev.name})")

    class _FakeEvent:
        _next = 0

        def __init__(self, enable_timing: bool = False):
            self.name = f"ev{type(self)._next}"
            type(self)._next += 1

        def record(self, stream: Any) -> None:
            timeline.append(f"record({self.name}@{stream.name})")

    compute_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    comb_s = _FakeStream("comb")
    last_comb_s = _FakeStream("last_comb")
    moe_s = _FakeStream("moe") if use_green else None

    @contextlib.contextmanager
    def _fake_stream_ctx(s: Any):
        prev = active_stream[0]
        active_stream[0] = s.name
        try:
            yield
        finally:
            active_stream[0] = prev

    class _FakeCuda:
        Event = _FakeEvent

        @staticmethod
        def stream(s: Any):
            return _fake_stream_ctx(s)

    class _FakeSharedExperts:
        def __init__(self) -> None:
            self.last_out: torch.Tensor | None = None
            self._out: torch.Tensor | None = None

        def uses_mk_internal_overlap(self, inp: Any) -> bool:
            return True

        def __call__(self, inp: Any, order: Any) -> None:
            timeline.append(f"shared_experts@{active_stream[0]}")
            self._out = inp.clone()
            self.last_out = self._out

        def pop_ready_output(self) -> torch.Tensor | None:
            out = self._out
            self._out = None
            return out

        def restore_output(self, out: torch.Tensor) -> None:
            self._out = out

    class _FakeDelegate:
        pass

    class _FakeFusedExperts:
        quant_config = SimpleNamespace(
            is_mxfp8=False, is_fp8=False, is_block_quantized=False
        )
        expects_unquantized_inputs = False
        a1_scale = None
        a2_scale = None
        w1_scale = None
        w2_scale = None
        w1_scale_2 = None
        w2_scale_2 = None

        def finalize_weight_and_reduce_impl(self):
            return _FakeDelegate()

        def apply(self, output, *args, **kwargs):
            timeline.append(f"moe@{active_stream[0]}")

    fake_torch = SimpleNamespace(
        Tensor=torch.Tensor,
        bfloat16=torch.bfloat16,
        float8_e4m3fn=torch.float8_e4m3fn,
        float32=torch.float32,
        int32=torch.int32,
        uint8=torch.uint8,
        zeros=torch.zeros,
        empty=torch.empty,
        cuda=_FakeCuda,
    )

    ns: dict[str, Any] = {
        "Any": Any,
        "torch": fake_torch,
        "envs": SimpleNamespace(
            VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK=False,
            VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE=defer_env,
            VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS=0,
            VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE=overlap_tail,
            VLLM_EPLB_GEMM_DIAG_INTERVAL=0,
        ),
        "dbo_enabled": lambda: False,
        "current_stream": lambda: compute_s,
        "flush_pending_chunk_combine": lambda: None,
        "register_pending_chunk_combine": lambda p: (
            registered.append(p),
            timeline.append(f"defer_last(ready={p.ready_rows})"),
        ),
        "PendingChunkCombine": _PendingChunkCombine,
        "TopKWeightAndReduceDelegate": _FakeDelegate,
        "QuantizedActivation": type("QuantizedActivation", (), {}),
        "SharedExpertsOrder": SimpleNamespace(MK_INTERNAL_OVERLAPPED="mk"),
        "_SHARED_EXPERT_PREQUANT_MIN_ROWS": 10**9,
        "_dispatch_before_shared_mode": lambda: "always" if use_green else "off",
        "_resolve_chunk_pipeline_ranges": lambda n, nc, cap, max_t, chunk_sizes=None: [
            (0, 2),
            (2, 4),
        ],
        "mk": SimpleNamespace(
            ExpertTokensMetadata=lambda **kw: SimpleNamespace(**kw),
            UnfinalizedMoEOutput=type("UnfinalizedMoEOutput", (), {}),
        ),
        "MoEActivation": Any,
        "SharedExperts": Any,
        "SharedExpertsInput": Any,
    }
    run_chunk_pipeline = _extract_method(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        "FlashInferRdmaPrepareAndFinalize",
        "run_chunk_pipeline",
        ns,
    )

    buf = SimpleNamespace(dispatch_dtype="bf16")
    pf = SimpleNamespace(
        _chunk_pipeline=True,
        _hybrid_chunk_pipeline=False,
        SUPPORTED_HIDDEN_SIZES=(3584,),
        max_tokens_per_rank=512,
        _chunk_pipeline_accumulate_shared_output=False,
        _chunk_pipeline_defer_last_combine=True,
        _chunk_pipeline_defer_separate_shared=allow_separate,
        _chunk_buffers=(buf, buf),
        _compact_dispatch=False,
        _pipeline_comm_stream=disp_s,
        _pipeline_combine_stream=comb_s,
        _pipeline_moe_stream=moe_s,
        _pipeline_moe_green_sms=156 if use_green else None,
        _pipeline_last_combine_stream=last_comb_s,
        _pipeline_comm_disjoint=False,
        _ev_prep_done=None,
        _ev_rest_quant_done=None,
        _ev_moe_entry=None,
        _ev_shared_w2_done=None,
        _ev_w13_first=None,
        _ev_w13_last=None,
        _ev_chunk_d=[],
        _ev_chunk_moe=[],
        _ev_chunk_c=[],
        runtime_max_rdma_top_k=lambda: 16,
        _map_global_to_physical_ids=lambda ids: ids,
        _wire_modes=lambda b, qc, df: (False, False),
        _is_planned_reduction=lambda b: False,
        _get_wave_dispatch_out=lambda *a, **kw: torch.empty(1),
        _needs_combine_global_scale=lambda b: False,
        _use_pipeline_cuda_streams=lambda a1: True,
        _ensure_chunk_events=lambda n: (
            pf._ev_chunk_d.extend(_FakeEvent() for _ in range(n - len(pf._ev_chunk_d))),
            pf._ev_chunk_moe.extend(
                _FakeEvent() for _ in range(n - len(pf._ev_chunk_moe))
            ),
            pf._ev_chunk_c.extend(_FakeEvent() for _ in range(n - len(pf._ev_chunk_c))),
        ),
        _record_stream=lambda t, s: recorded_streams.append((id(t), s.name)),
        _buffer_supports_combine_accumulate=lambda b: False,
        supports_chunk_pipeline_combine_accumulate=lambda: False,
        _dispatch=lambda b, x, ids, out, scales, weights: SimpleNamespace(
            data=x, scales=None, counts=torch.zeros(1), handle=SimpleNamespace()
        ),
        _combine=lambda b, eo, h, dest, r, accumulate=False: timeline.append(
            f"combine@{active_stream[0]}(accum={accumulate},rows={dest.shape[0]})"
        ),
        _postprocess_recv=lambda data, *a: (data, None),
        _allocate_chunk_pipeline_buffers=lambda *a, **kw: (
            (torch.empty(1), torch.empty(1)),
            torch.empty(1),
            (torch.empty((2, 3584)), torch.empty((2, 3584))),
        ),
        _resolve_chunk_w13_w2_sms=lambda *a: (None, None),
    )

    se = _FakeSharedExperts()
    out = torch.zeros((4, 3584), dtype=torch.bfloat16)
    a1 = torch.zeros((4, 3584), dtype=torch.bfloat16)
    se_in = torch.zeros((4, 7168), dtype=torch.bfloat16)
    ret = run_chunk_pipeline(
        pf,
        output=out,
        a1=a1,
        w1=torch.zeros((2, 8, 3584), dtype=torch.bfloat16),
        w2=torch.zeros((2, 3584, 4), dtype=torch.bfloat16),
        topk_weights=torch.ones((4, 2), dtype=torch.float32),
        topk_ids=torch.zeros((4, 2), dtype=torch.int32),
        activation=None,
        global_num_experts=4,
        local_num_experts=2,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),
        chunk_cap=2,
        num_chunks=2,
        shared_experts=se,
        shared_experts_input=se_in,
    )
    assert ret is out
    c0_ev = pf._ev_chunk_c[0].name
    c1_ev = pf._ev_chunk_c[1].name
    if use_green:
        # P1-2 fix: se_out allocated on moe_stream MUST be record_stream'd on
        # compute_stream so CUDA allocator cannot reuse it before tail add.
        assert se.last_out is not None
        assert (id(se.last_out), "compute") in recorded_streams
        assert se.pop_ready_output() is se.last_out
    if expect_deferred:
        assert len(registered) == 1
        assert registered[0].tensor_data_ptr == out.data_ptr()
        assert registered[0].ready_rows == 2
        assert registered[0].done_event is pf._ev_chunk_c[1]
        assert f"wait(compute<-{c0_ev})" in timeline
        assert f"wait(compute<-{c1_ev})" not in timeline
    else:
        assert registered == []
        assert f"wait(compute<-{c1_ev})" in timeline


# ---------------------------------------------------------------------------
# 3. Phase 1 (Mode 1) + Phase 1+2 (Mode 2) from REAL _maybe_pad_hidden_states
# ---------------------------------------------------------------------------


def _build_phase12_helpers(
    rt: SimpleNamespace,
    attn_res_fn,
    *,
    piecewise_cg: bool = False,
    capture_warmup: bool = False,
    sm100_native_attn_res: bool = False,
    env_defer_mode: int = 0,
):
    class _RoutedScaleMode:
        OUTPUT_FP16_GUARD = "fp16_guard"
        DEFAULT = "default"

    class _ZeroExpertRouter:
        pass

    moe_ns: dict[str, Any] = {
        "Any": Any,
        "Callable": Any,
        "F": torch.nn.functional,
        "torch": torch,
        "QuantizedActivation": type("QuantizedActivation", (), {}),
        "RoutedScaleMode": _RoutedScaleMode,
        "ZeroExpertRouter": _ZeroExpertRouter,
        "in_piecewise_cudagraph": lambda: piecewise_cg,
        "in_cudagraph_capture_warmup": lambda: capture_warmup,
        "in_cudagraph_capture_or_warmup": lambda: capture_warmup,
        "PendingChunkCombine": rt.PendingChunkCombine,
        "has_pending_chunk_combine": rt.has_pending_chunk_combine,
        "pop_pending_chunk_combine": rt.pop_pending_chunk_combine,
        "register_pending_chunk_combine": rt.register_pending_chunk_combine,
        "wait_pending_chunk_combine": rt.wait_pending_chunk_combine,
        "flush_pending_chunk_combine": rt.flush_pending_chunk_combine,
    }
    _extract_top_level(
        "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        ("_DeferredRoutedTailEvent",),
        moe_ns,
    )
    maybe_pad = _extract_method(
        "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "MoERunner",
        "_maybe_pad_hidden_states",
        moe_ns,
    )
    maybe_scale = _extract_method(
        "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "MoERunner",
        "_maybe_apply_routed_scale_to_output",
        moe_ns,
    )
    can_defer = _extract_method(
        "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "MoERunner",
        "_can_defer_chunk_combine_separate_shared",
        moe_ns,
    )
    try_apply = _extract_method(
        "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "MoERunner",
        "_try_apply_deferred_post_combine",
        moe_ns,
    )

    if sm100_native_attn_res:
        fake_ops = SimpleNamespace(_C=SimpleNamespace(kimi_k3_attn_res=object()))
        model_torch: Any = SimpleNamespace(
            Tensor=torch.Tensor,
            ops=fake_ops,
            compiler=torch.compiler,
            cuda=torch.cuda,
        )
    else:
        model_torch = torch

    fake_platform = SimpleNamespace(
        is_device_capability_family=lambda fam: bool(
            sm100_native_attn_res and fam == 100
        )
    )

    attn_res_ns: dict[str, Any] = {
        "torch": model_torch,
        "current_platform": fake_platform,
    }
    _extract_top_level(
        "vllm/models/kimi_k3/nvidia/ops/attn_res.py",
        ("uses_native_sm100_attn_res",),
        attn_res_ns,
    )

    model_ns: dict[str, Any] = {
        "Any": Any,
        "Iterable": Any,
        "nn": torch.nn,
        "torch": model_torch,
        "envs": SimpleNamespace(VLLM_KIMI_K3_DEFER_LAST_COMBINE=env_defer_mode),
        "CompilationMode": _FakeCompilationMode,
        "CUDAGraphMode": _FakeCUDAGraphMode,
        "current_platform": fake_platform,
        "MoERunner": type("MoERunner", (), {}),
        "attn_res": attn_res_fn,
        "uses_native_sm100_attn_res": attn_res_ns["uses_native_sm100_attn_res"],
        "in_piecewise_cudagraph": lambda: piecewise_cg,
        "in_cudagraph_capture_warmup": lambda: capture_warmup,
        "in_cudagraph_capture_or_warmup": lambda: capture_warmup,
        "abort_pending_chunk_combine": rt.abort_pending_chunk_combine,
        "flush_pending_chunk_combine": rt.flush_pending_chunk_combine,
        "pop_pending_chunk_combine": rt.pop_pending_chunk_combine,
        "wait_pending_chunk_combine": rt.wait_pending_chunk_combine,
    }
    _extract_top_level(
        "vllm/models/kimi_k3/nvidia/model.py",
        (
            "_abort_pending_combine_comm_only",
            "_attn_res_with_pending_combine",
            "_enable_kimi_defer_last_combine",
        ),
        model_ns,
    )
    return SimpleNamespace(
        RoutedScaleMode=_RoutedScaleMode,
        ZeroExpertRouter=_ZeroExpertRouter,
        DeferredRoutedTailEvent=moe_ns["_DeferredRoutedTailEvent"],
        maybe_pad=maybe_pad,
        maybe_scale=maybe_scale,
        can_defer=can_defer,
        try_apply=try_apply,
        abort_comm_only=model_ns["_abort_pending_combine_comm_only"],
        attn_res_with_pending=model_ns["_attn_res_with_pending_combine"],
        enable_defer=model_ns["_enable_kimi_defer_last_combine"],
        MoERunner=model_ns["MoERunner"],
    )


@pytest.mark.parametrize("defer_mode", [1, 2])
@pytest.mark.parametrize("routed_scale", [1.0, 2.446])
@pytest.mark.parametrize("block_write_idx", [-1, 2])
@pytest.mark.parametrize("with_output_norm", [True, False])
@pytest.mark.parametrize("with_shared", [True, False])
@pytest.mark.parametrize("accumulates_residual", [False, True])
def test_phase1_and_phase2_from_real_maybe_pad_overlap_and_exact_ref(
    defer_mode: int,
    routed_scale: float,
    block_write_idx: int,
    with_output_norm: bool,
    with_shared: bool,
    accumulates_residual: bool,
):
    """P1-1 regression + Mode 1 (Phase 1 only) & Mode 2 (Phase 1 + Phase 2):
    Starts from REAL `_maybe_pad_hidden_states` with Kimi-K3.1 latent/full dim
    ratio (32->64, mirroring 3584->7168), proving `og_hidden_dim_post_xform`
    == `shared.shape[-1]` does NOT prematurely flush deferred combine, Mode 1
    joins inside `MoERunner` with zero cross-layer pending, and Mode 2 overlaps
    `attn_res[:ready_rows]` directly into preallocated `out=` with zero
    `torch.cat`."""
    torch.manual_seed(42)
    M, D_lat, D_hid, R = 640, 32, 64, 4
    ready_rows = 320  # head=320 >= 256, tail=320 >= 256

    rt = _make_pending_runtime()
    events: list[str] = []
    out_ptrs: list[int] = []

    def _traced_attn_res(prefix, delta, blocks, *args, out=None, **kwargs):
        events.append(f"attn_res({prefix.shape[0]},out={out is not None})")
        if out is not None:
            out_ptrs.append(out.data_ptr())
        assert delta is None or not torch.isnan(delta).any(), (
            "attn_res read uncompleted tail rows before C(last) finished!"
        )
        return _reference_attn_res(prefix, delta, blocks, *args, out=out, **kwargs)

    h = _build_phase12_helpers(rt, _traced_attn_res)

    norm_w = torch.randn(D_lat, dtype=torch.bfloat16)
    up_w = torch.randn(D_hid, D_lat, dtype=torch.bfloat16) * 0.1

    class _Transform:
        def __init__(self, accum: bool):
            self.accumulates_residual = accum

        def __call__(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            events.append(f"transform({x.shape[0]})")
            assert not torch.isnan(x).any(), (
                "transform read uncompleted tail rows before C(last) finished!"
            )
            xf = x.float()
            rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            xn = ((xf * rstd) * norm_w.float()).to(x.dtype)
            y = torch.mm(xn, up_w.t())
            if residual is not None:
                return residual.add_(y)
            return y

    fused_full = torch.randn(M, D_lat, dtype=torch.bfloat16)
    shared_full = torch.randn(M, D_hid, dtype=torch.bfloat16) if with_shared else None
    prefix_init = torch.randn(M, D_hid, dtype=torch.bfloat16)
    blocks_init = torch.randn(M, R, D_hid, dtype=torch.bfloat16)
    prefix_ref = prefix_init.clone()
    blocks_ref = blocks_init.clone()
    ar_norm_w = torch.randn(D_hid, dtype=torch.bfloat16)
    ar_qk_w = torch.randn(D_hid, dtype=torch.bfloat16) * 0.1
    out_norm_w = torch.randn(D_hid, dtype=torch.bfloat16) if with_output_norm else None

    # Reference single-shot execution (unsplit)
    ref_xform = _Transform(accumulates_residual)
    fused_ref = fused_full.clone()
    if routed_scale != 1.0:
        fused_ref *= routed_scale
    if shared_full is not None and accumulates_residual:
        moe_ref = ref_xform(fused_ref, residual=shared_full.clone())
    else:
        moe_ref = ref_xform(fused_ref)
        if shared_full is not None:
            moe_ref = shared_full + moe_ref
    out_ref = _reference_attn_res(
        prefix_ref,
        moe_ref,
        blocks_ref,
        ar_norm_w,
        ar_qk_w,
        out_norm_w,
        num_blocks=2,
        block_write_idx=block_write_idx,
        eps=1e-6,
        output_norm_eps=1e-6 if with_output_norm else 0.0,
    )
    events.clear()

    # Step 0: Run the REAL `_maybe_pad_hidden_states` just like Kimi-K3.1!
    pad_runner = SimpleNamespace(
        routed_output_transform=_Transform(accumulates_residual),
        moe_config=SimpleNamespace(hidden_dim=D_lat),
        _quant_method=SimpleNamespace(skip_forward_padding=True),
    )
    _, pre_trunc, post_trunc = h.maybe_pad(pad_runner, shared_full, fused_full)
    assert pre_trunc is None
    assert post_trunc == (D_hid if with_shared else None)

    # Deferred execution: poison tail rows with NaN until C(last) completes!
    fused_def = fused_full.clone()
    tail_truth = fused_full[ready_rows:].clone()
    fused_def[ready_rows:] = float("nan")
    prefix_def = prefix_init.clone()
    blocks_def = blocks_init.clone()

    class _FakeCombineEvent:
        def wait(self) -> None:
            events.append("wait_c_last")
            fused_def[ready_rows:].copy_(tail_truth)

    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=fused_def.data_ptr(),
            ready_rows=ready_rows,
            done_event=_FakeCombineEvent(),
            keepalive=(fused_def,),
        )
    )

    xform = _Transform(accumulates_residual)
    runner = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=defer_mode,
        routed_output_transform=xform,
        routed_scaling_factor=routed_scale,
        routed_scale_mode=h.RoutedScaleMode.DEFAULT,
        router=SimpleNamespace(),
        moe_config=SimpleNamespace(
            is_sequence_parallel=True,
            tp_size=8,
            ep_size=48,
            pcp_size=1,
            skip_final_all_reduce=False,
        ),
        _maybe_reduce_shared_expert_output=lambda s, r: s,
        apply_routed_output_transform=lambda x, residual=None: (
            xform(x) if residual is None else xform(x, residual=residual)
        ),
    )
    runner._maybe_apply_routed_scale_to_output = lambda s, f: h.maybe_scale(
        runner, s, f
    )

    moe_def = h.try_apply(
        runner,
        fused_def,
        shared_full.clone() if shared_full is not None else None,
        og_hidden_dim_pre_xform=pre_trunc,
        og_hidden_dim_post_xform=post_trunc,
        fused_output_is_reduced=True,
    )
    assert moe_def is not None
    if defer_mode == 1:
        # Mode 1: joined inside MoERunner, zero cross-layer pending.
        assert not rt.has_pending_chunk_combine()
        assert events == [
            f"transform({ready_rows})",
            "wait_c_last",
            f"transform({M - ready_rows})",
        ]
    else:
        # Mode 2: tail deferred to next-layer attn_res.
        assert rt.has_pending_chunk_combine()
        assert events == [f"transform({ready_rows})"]

    # KimiMoE.forward returns .view(M, D_hid) (must preserve data_ptr!)
    moe_view = moe_def.view(M, D_hid)
    assert moe_view.data_ptr() == moe_def.data_ptr()

    out_def = h.attn_res_with_pending(
        prefix_def,
        moe_view,
        blocks_def,
        ar_norm_w,
        ar_qk_w,
        out_norm_w,
        num_blocks=2,
        block_write_idx=block_write_idx,
        eps=1e-6,
        output_norm_eps=1e-6 if with_output_norm else 0.0,
    )

    if defer_mode == 1:
        assert events == [
            f"transform({ready_rows})",
            "wait_c_last",
            f"transform({M - ready_rows})",
            f"attn_res({M},out=False)",
        ]
    else:
        assert events == [
            f"transform({ready_rows})",
            f"attn_res({ready_rows},out=True)",
            "wait_c_last",
            f"transform({M - ready_rows})",
            f"attn_res({M - ready_rows},out=True)",
        ]
        # Zero torch.cat: head wrote directly to out_def[:ready_rows].
        assert out_ptrs[0] == out_def.data_ptr()

    assert not rt.has_pending_chunk_combine()
    assert torch.equal(out_def, out_ref)
    assert torch.equal(prefix_def, prefix_ref)
    assert torch.equal(blocks_def, blocks_ref)


# ---------------------------------------------------------------------------
# 4. P1-7 / P1-8 / P1-9 / P1-10 safety, OOM, SM100, tiny-tail & CG gates
# ---------------------------------------------------------------------------


def test_p1_7_phase2_new_empty_oom_aborts_comm_only_without_tail_gemm():
    """P1-7: If `prefix_sum.new_empty(...)` raises OOM after
    `pop_pending_chunk_combine`, Phase 2 MUST wait the underlying RDMA C(last)
    event via `abort_wait()` and MUST NOT launch the deferred tail GEMM."""
    M, D_hid, R = 640, 64, 3
    ready_rows = 320
    rt = _make_pending_runtime()
    events: list[str] = []

    h = _build_phase12_helpers(rt, _reference_attn_res)

    raw_rdma_pending = rt.PendingChunkCombine(
        tensor_data_ptr=999,
        ready_rows=ready_rows,
        done_event=SimpleNamespace(wait=lambda: events.append("rdma_c_last_wait")),
        keepalive=(),
    )
    tail_event = h.DeferredRoutedTailEvent(
        raw_rdma_pending,
        lambda: events.append("TAIL_GEMM_MUST_NOT_RUN"),
    )
    delta = torch.randn(M, D_hid, dtype=torch.bfloat16)
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta.data_ptr(),
            ready_rows=ready_rows,
            done_event=tail_event,
            keepalive=(delta,),
        )
    )

    class _OomPrefixTensor(torch.Tensor):
        def new_empty(self, *args, **kwargs):
            raise MemoryError("simulated CUDA OOM in Phase 2 new_empty")

    prefix_oom = torch.randn(M, D_hid, dtype=torch.bfloat16).as_subclass(
        _OomPrefixTensor
    )
    with pytest.raises(MemoryError, match="simulated CUDA OOM"):
        h.attn_res_with_pending(
            prefix_oom,
            delta,
            torch.randn(M, R, D_hid, dtype=torch.bfloat16),
            torch.randn(D_hid, dtype=torch.bfloat16),
            torch.randn(D_hid, dtype=torch.bfloat16),
            None,
            num_blocks=2,
            block_write_idx=-1,
            eps=1e-6,
            output_norm_eps=0.0,
        )

    assert events == ["rdma_c_last_wait"]
    assert not rt.has_pending_chunk_combine()
    # Calling wait/abort again is idempotent and does not launch tail GEMM.
    tail_event.wait()
    tail_event.abort_wait()
    assert events == ["rdma_c_last_wait"]


def test_p1_8_sm100_native_attn_res_never_bypassed_by_phase2_split():
    """P1-8: On SM100/SM103 with native `torch.ops._C.kimi_k3_attn_res` and
    dense `hidden_size == 7168`, Phase 2 MUST wait C(last) and call single-shot
    `attn_res(..., out=None)` so the native CUDA kernel is never bypassed via
    Triton `out=`."""
    M, D_hid, R = 640, 7168, 3
    ready_rows = 320
    rt = _make_pending_runtime()
    events: list[str] = []

    def _traced_attn_res(prefix, delta, blocks, *args, out=None, **kwargs):
        events.append(f"attn_res({prefix.shape[0]},out={out is not None})")
        return _reference_attn_res(prefix, delta, blocks, *args, out=out, **kwargs)

    h = _build_phase12_helpers(rt, _traced_attn_res, sm100_native_attn_res=True)

    delta_truth = torch.randn(M, D_hid, dtype=torch.bfloat16)
    delta = delta_truth.clone()
    delta[ready_rows:] = float("nan")
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta.data_ptr(),
            ready_rows=ready_rows,
            done_event=SimpleNamespace(
                wait=lambda: (
                    events.append("wait_c_last"),
                    delta[ready_rows:].copy_(delta_truth[ready_rows:]),
                )
            ),
            keepalive=(delta,),
        )
    )
    out = h.attn_res_with_pending(
        torch.randn(M, D_hid, dtype=torch.bfloat16),
        delta,
        torch.randn(M, R, D_hid, dtype=torch.bfloat16),
        torch.randn(D_hid, dtype=torch.bfloat16),
        torch.randn(D_hid, dtype=torch.bfloat16),
        None,
        num_blocks=2,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    assert events == ["wait_c_last", f"attn_res({M},out=False)"]
    assert not torch.isnan(out).any()
    assert not rt.has_pending_chunk_combine()


@pytest.mark.parametrize(
    ("num_tokens", "ready_rows"),
    [
        (16, 0),
        (16, 16),
        (600, 100),  # head < 256
        (600, 500),  # tail = 100 < 256
        (2049, 2048),  # tail = 1 < 256 (P1-9 tiny GEMM tail)
    ],
)
def test_p1_9_phase1_short_head_or_tail_under_256_falls_back_and_waits(
    num_tokens: int, ready_rows: int
):
    """P1-9: Phase 1 enforces `256 <= ready_rows <= M - 256` before splitting
    the `routed_output_transform` GEMM so tiny tails like `2048 + 1` never
    incur an extra low-occupancy GEMM launch."""
    D_lat, D_hid = 16, 32
    rt = _make_pending_runtime()
    h = _build_phase12_helpers(rt, _reference_attn_res)

    waited: list[bool] = []
    transform_calls: list[int] = []
    fused = torch.randn(num_tokens, D_lat, dtype=torch.bfloat16)
    shared = torch.randn(num_tokens, D_hid, dtype=torch.bfloat16)
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=fused.data_ptr(),
            ready_rows=ready_rows,
            done_event=SimpleNamespace(wait=lambda: waited.append(True)),
            keepalive=(fused,),
        )
    )
    runner = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=2,
        routed_output_transform=SimpleNamespace(),
        routed_scaling_factor=1.0,
        routed_scale_mode=h.RoutedScaleMode.DEFAULT,
        router=SimpleNamespace(),
        moe_config=SimpleNamespace(
            is_sequence_parallel=True,
            tp_size=8,
            ep_size=48,
            pcp_size=1,
            skip_final_all_reduce=False,
        ),
        _maybe_reduce_shared_expert_output=lambda s, r: s,
        apply_routed_output_transform=lambda x, residual=None: (
            transform_calls.append(x.shape[0]),
            x,
        )[1],
    )
    res = h.try_apply(
        runner,
        fused,
        shared,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=D_hid,
        fused_output_is_reduced=True,
    )
    assert res is None
    assert waited == [True]
    assert transform_calls == []
    assert not rt.has_pending_chunk_combine()


def test_phase2_short_tail_under_256_skips_split_for_triton_regime_consistency():
    M, D_hid, R = 600, 64, 3
    ready_rows = 500
    rt = _make_pending_runtime()
    events: list[str] = []

    def _traced_attn_res(prefix, delta, blocks, *args, out=None, **kwargs):
        events.append(f"attn_res({prefix.shape[0]},out={out is not None})")
        return _reference_attn_res(prefix, delta, blocks, *args, out=out, **kwargs)

    h = _build_phase12_helpers(rt, _traced_attn_res)

    delta_truth = torch.randn(M, D_hid, dtype=torch.bfloat16)
    delta = delta_truth.clone()
    delta[ready_rows:] = float("nan")
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta.data_ptr(),
            ready_rows=ready_rows,
            done_event=SimpleNamespace(
                wait=lambda: (
                    events.append("wait_c_last"),
                    delta[ready_rows:].copy_(delta_truth[ready_rows:]),
                )
            ),
            keepalive=(delta,),
        )
    )
    out = h.attn_res_with_pending(
        torch.randn(M, D_hid, dtype=torch.bfloat16),
        delta,
        torch.randn(M, R, D_hid, dtype=torch.bfloat16),
        torch.randn(D_hid, dtype=torch.bfloat16),
        torch.randn(D_hid, dtype=torch.bfloat16),
        None,
        num_blocks=2,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    assert events == ["wait_c_last", f"attn_res({M},out=False)"]
    assert not torch.isnan(out).any()
    assert not rt.has_pending_chunk_combine()


def test_real_post_xform_truncation_still_flushes_safely():
    """When og_hidden_dim_post_xform != shared_output.shape[-1], real truncation
    is needed and pending combine must flush rather than skipping truncation."""
    M, D_lat, D_hid = 640, 16, 32
    rt = _make_pending_runtime()
    h = _build_phase12_helpers(rt, _reference_attn_res)

    waited = []
    fused = torch.randn(M, D_lat, dtype=torch.bfloat16)
    shared = torch.randn(M, D_hid, dtype=torch.bfloat16)
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=fused.data_ptr(),
            ready_rows=320,
            done_event=SimpleNamespace(wait=lambda: waited.append(True)),
            keepalive=(fused,),
        )
    )
    runner = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=2,
        routed_output_transform=SimpleNamespace(),
        routed_scaling_factor=1.0,
        routed_scale_mode=h.RoutedScaleMode.DEFAULT,
        router=SimpleNamespace(),
        moe_config=SimpleNamespace(
            is_sequence_parallel=True,
            tp_size=8,
            ep_size=48,
            pcp_size=1,
            skip_final_all_reduce=False,
        ),
    )
    res = h.try_apply(
        runner,
        fused,
        shared,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=D_hid - 4,
        fused_output_is_reduced=True,
    )
    assert res is None
    assert waited == [True]
    assert not rt.has_pending_chunk_combine()


def test_deepseek_v41_isolation_leaves_pending_completely_untouched():
    """DeepSeek-V4.1 has `_defer_chunk_combine_separate_shared_mode=0`, so
    `_try_apply_deferred_post_combine` returns immediately without inspecting
    or flushing DeepSeek's PendingChunkCombine."""
    M, D = 640, 32
    rt = _make_pending_runtime()
    h = _build_phase12_helpers(rt, _reference_attn_res)

    waited = []
    fused = torch.randn(M, D, dtype=torch.bfloat16)
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=fused.data_ptr(),
            ready_rows=320,
            done_event=SimpleNamespace(wait=lambda: waited.append(True)),
            keepalive=(fused,),
        )
    )
    runner = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=0,
        routed_output_transform=None,
        routed_scaling_factor=1.0,
        routed_scale_mode=h.RoutedScaleMode.DEFAULT,
        router=SimpleNamespace(),
        moe_config=SimpleNamespace(
            is_sequence_parallel=False,
            tp_size=1,
            ep_size=16,
            pcp_size=1,
            skip_final_all_reduce=False,
        ),
    )
    res = h.try_apply(
        runner,
        fused,
        None,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=None,
        fused_output_is_reduced=True,
    )
    assert res is None
    assert waited == []
    assert rt.has_pending_chunk_combine()
    rt.flush_pending_chunk_combine()
    assert waited == [True]


def test_exception_in_shared_reduce_phase1_and_phase2_always_waits_c_last():
    """Exceptions at EVERY stage after pop (including inside
    `_maybe_reduce_shared_expert_output`, Phase 1 head, and Phase 2 head)
    must still wait C(last) and clear TLS pending state."""
    M, D_lat, D_hid, R = 640, 16, 32, 3
    rt = _make_pending_runtime()

    def _boom_attn_res(*args, **kwargs):
        raise RuntimeError("phase2 boom")

    h = _build_phase12_helpers(rt, _boom_attn_res)

    # Case A: `_maybe_reduce_shared_expert_output` raises after pop
    waited_s: list[bool] = []
    fused_s = torch.randn(M, D_lat, dtype=torch.bfloat16)
    shared_s = torch.randn(M, D_hid, dtype=torch.bfloat16)
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=fused_s.data_ptr(),
            ready_rows=320,
            done_event=SimpleNamespace(wait=lambda: waited_s.append(True)),
            keepalive=(fused_s,),
        )
    )
    runner_s = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=2,
        routed_output_transform=SimpleNamespace(),
        routed_scaling_factor=1.0,
        routed_scale_mode=h.RoutedScaleMode.DEFAULT,
        router=SimpleNamespace(),
        moe_config=SimpleNamespace(
            is_sequence_parallel=True,
            tp_size=8,
            ep_size=48,
            pcp_size=1,
            skip_final_all_reduce=False,
        ),
        _maybe_reduce_shared_expert_output=lambda s, r: (_ for _ in ()).throw(
            RuntimeError("shared reduce boom")
        ),
    )
    with pytest.raises(RuntimeError, match="shared reduce boom"):
        h.try_apply(
            runner_s,
            fused_s,
            shared_s,
            og_hidden_dim_pre_xform=None,
            og_hidden_dim_post_xform=D_hid,
            fused_output_is_reduced=True,
        )
    assert waited_s == [True]
    assert not rt.has_pending_chunk_combine()

    # Case B: Phase 1 head raises -> C(last) still waited & pending cleared
    waited_a: list[bool] = []
    fused_a = torch.randn(M, D_lat, dtype=torch.bfloat16)
    shared_a = torch.randn(M, D_hid, dtype=torch.bfloat16)
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=fused_a.data_ptr(),
            ready_rows=320,
            done_event=SimpleNamespace(wait=lambda: waited_a.append(True)),
            keepalive=(fused_a,),
        )
    )
    runner_a = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=2,
        routed_output_transform=SimpleNamespace(),
        routed_scaling_factor=1.0,
        routed_scale_mode=h.RoutedScaleMode.DEFAULT,
        router=SimpleNamespace(),
        moe_config=SimpleNamespace(
            is_sequence_parallel=True,
            tp_size=8,
            ep_size=48,
            pcp_size=1,
            skip_final_all_reduce=False,
        ),
        _maybe_reduce_shared_expert_output=lambda s, r: s,
        apply_routed_output_transform=lambda x, residual=None: (_ for _ in ()).throw(
            RuntimeError("phase1 boom")
        ),
    )
    runner_a._maybe_apply_routed_scale_to_output = lambda s, f: h.maybe_scale(
        runner_a, s, f
    )
    with pytest.raises(RuntimeError, match="phase1 boom"):
        h.try_apply(
            runner_a,
            fused_a,
            shared_a,
            og_hidden_dim_pre_xform=None,
            og_hidden_dim_post_xform=D_hid,
            fused_output_is_reduced=True,
        )
    assert waited_a == [True]
    assert not rt.has_pending_chunk_combine()

    # Case C: Phase 2 head raises -> abort_wait() waits C(last) without tail GEMM
    events_b: list[str] = []
    delta_b = torch.randn(M, D_hid, dtype=torch.bfloat16)
    raw_b = rt.PendingChunkCombine(
        tensor_data_ptr=777,
        ready_rows=320,
        done_event=SimpleNamespace(wait=lambda: events_b.append("rdma_wait")),
        keepalive=(),
    )
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta_b.data_ptr(),
            ready_rows=320,
            done_event=h.DeferredRoutedTailEvent(
                raw_b, lambda: events_b.append("tail_gemm_should_skip")
            ),
            keepalive=(delta_b,),
        )
    )
    with pytest.raises(RuntimeError, match="phase2 boom"):
        h.attn_res_with_pending(
            torch.randn(M, D_hid, dtype=torch.bfloat16),
            delta_b,
            torch.randn(M, R, D_hid, dtype=torch.bfloat16),
            torch.randn(D_hid, dtype=torch.bfloat16),
            torch.randn(D_hid, dtype=torch.bfloat16),
            None,
            num_blocks=2,
            block_write_idx=-1,
            eps=1e-6,
            output_norm_eps=0.0,
        )
    assert events_b == ["rdma_wait"]
    assert not rt.has_pending_chunk_combine()


def test_enable_kimi_defer_last_combine_opt_in_and_cudagraph_gates():
    """P1-10: Default env=0 MUST keep deferral off; PIECEWISE/FULL CUDA graph
    modes MUST stay off; only explicit mode 1/2 + CUDAGraphMode.NONE + SP/TP1
    opts in MoERunner layers without touching `_defer_last_combine_to_next_mhc`."""
    rt = _make_pending_runtime()
    h = _build_phase12_helpers(rt, _reference_attn_res, env_defer_mode=0)

    def _make_layers():
        moe_experts = h.MoERunner()
        moe_experts._defer_last_combine_to_next_mhc = False
        moe_experts._defer_chunk_combine_separate_shared_mode = 0
        mega_experts = SimpleNamespace(
            _defer_last_combine_to_next_mhc=False,
            _defer_chunk_combine_separate_shared_mode=0,
        )
        layers = [
            SimpleNamespace(mlp=SimpleNamespace()),
            SimpleNamespace(block_sparse_moe=SimpleNamespace(experts=moe_experts)),
            SimpleNamespace(block_sparse_moe=SimpleNamespace(experts=mega_experts)),
        ]
        return layers, moe_experts, mega_experts

    # Default env=0 -> stays off.
    layers, moe_experts, _ = _make_layers()
    h.enable_defer(
        layers,
        use_sequence_parallel=True,
        tp_size=8,
        compilation_mode=_FakeCompilationMode.NONE,
        cudagraph_mode=_FakeCUDAGraphMode.NONE,
    )
    assert moe_experts._defer_chunk_combine_separate_shared_mode == 0

    # Non-SP TP=8 -> stays off even with defer_mode=2.
    layers, moe_experts, _ = _make_layers()
    h.enable_defer(
        layers,
        use_sequence_parallel=False,
        tp_size=8,
        compilation_mode=_FakeCompilationMode.NONE,
        cudagraph_mode=_FakeCUDAGraphMode.NONE,
        defer_mode=2,
    )
    assert moe_experts._defer_chunk_combine_separate_shared_mode == 0

    # P1-12: torch.compile enabled (CompilationMode.VLLM_COMPILE) -> stays off
    # even when CUDAGraphMode.NONE + defer_mode=2!
    layers, moe_experts, _ = _make_layers()
    h.enable_defer(
        layers,
        use_sequence_parallel=True,
        tp_size=8,
        compilation_mode=_FakeCompilationMode.VLLM_COMPILE,
        cudagraph_mode=_FakeCUDAGraphMode.NONE,
        defer_mode=2,
    )
    assert moe_experts._defer_chunk_combine_separate_shared_mode == 0

    # CUDA graph enabled (PIECEWISE / FULL) -> stays off even with defer_mode=2.
    for cg_mode in (_FakeCUDAGraphMode.PIECEWISE, _FakeCUDAGraphMode.FULL):
        layers, moe_experts, _ = _make_layers()
        h.enable_defer(
            layers,
            use_sequence_parallel=True,
            tp_size=8,
            compilation_mode=_FakeCompilationMode.NONE,
            cudagraph_mode=cg_mode,
            defer_mode=2,
        )
        assert moe_experts._defer_chunk_combine_separate_shared_mode == 0

    # Opt-in mode 1 and mode 2 under pure eager (CompilationMode.NONE +
    # CUDAGraphMode.NONE) + SP TP=8.
    for mode in (1, 2):
        layers, moe_experts, mega_experts = _make_layers()
        h.enable_defer(
            layers,
            use_sequence_parallel=True,
            tp_size=8,
            compilation_mode=_FakeCompilationMode.NONE,
            cudagraph_mode=_FakeCUDAGraphMode.NONE,
            defer_mode=mode,
        )
        assert moe_experts._defer_chunk_combine_separate_shared_mode == mode
        assert moe_experts._defer_last_combine_to_next_mhc is False
        assert mega_experts._defer_chunk_combine_separate_shared_mode == 0


def test_can_defer_chunk_combine_separate_shared_and_cg_warmup_gates():
    rt = _make_pending_runtime()
    h = _build_phase12_helpers(rt, _reference_attn_res)
    h_cg = _build_phase12_helpers(rt, _reference_attn_res, piecewise_cg=True)
    h_warmup = _build_phase12_helpers(rt, _reference_attn_res, capture_warmup=True)

    def _runner(**overrides):
        base = dict(
            _defer_chunk_combine_separate_shared_mode=2,
            do_naive_dispatch_combine=False,
            moe_config=SimpleNamespace(
                pcp_size=1,
                is_lora_enabled=False,
                is_sequence_parallel=True,
                tp_size=8,
            ),
            router=SimpleNamespace(),
            _fused_output_is_reduced=True,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    assert h.can_defer(_runner(), accumulated_shared=False) is True
    assert (
        h.can_defer(
            _runner(_defer_chunk_combine_separate_shared_mode=1),
            accumulated_shared=False,
        )
        is True
    )
    assert h_cg.can_defer(_runner(), accumulated_shared=False) is False
    assert h_warmup.can_defer(_runner(), accumulated_shared=False) is False
    assert h.can_defer(_runner(), accumulated_shared=True) is False
    assert (
        h.can_defer(
            _runner(_defer_chunk_combine_separate_shared_mode=0),
            accumulated_shared=False,
        )
        is False
    )
    assert (
        h.can_defer(
            _runner(
                moe_config=SimpleNamespace(
                    pcp_size=1,
                    is_lora_enabled=False,
                    is_sequence_parallel=False,
                    tp_size=8,
                )
            ),
            accumulated_shared=False,
        )
        is False
    )
    assert (
        h.can_defer(
            _runner(
                moe_config=SimpleNamespace(
                    pcp_size=2,
                    is_lora_enabled=False,
                    is_sequence_parallel=True,
                    tp_size=8,
                )
            ),
            accumulated_shared=False,
        )
        is False
    )
    assert (
        h.can_defer(_runner(router=h.ZeroExpertRouter()), accumulated_shared=False)
        is False
    )


def test_delta_none_flushes_stale_pending_and_allreduce_flushes():
    M, D_lat, D_hid, R = 640, 16, 32, 3
    rt = _make_pending_runtime()
    h = _build_phase12_helpers(rt, _reference_attn_res)

    waited: list[bool] = []
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=12345,
            ready_rows=320,
            done_event=SimpleNamespace(wait=lambda: waited.append(True)),
            keepalive=(),
        )
    )
    h.attn_res_with_pending(
        torch.randn(M, D_hid, dtype=torch.bfloat16),
        None,
        torch.randn(M, R, D_hid, dtype=torch.bfloat16),
        torch.randn(D_hid, dtype=torch.bfloat16),
        torch.randn(D_hid, dtype=torch.bfloat16),
        None,
        num_blocks=2,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    assert waited == [True]
    assert not rt.has_pending_chunk_combine()

    waited2: list[bool] = []
    fused = torch.randn(M, D_lat, dtype=torch.bfloat16)
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=fused.data_ptr(),
            ready_rows=320,
            done_event=SimpleNamespace(wait=lambda: waited2.append(True)),
            keepalive=(fused,),
        )
    )
    runner = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=2,
        routed_output_transform=SimpleNamespace(),
        routed_scaling_factor=1.0,
        routed_scale_mode=h.RoutedScaleMode.DEFAULT,
        router=SimpleNamespace(),
        moe_config=SimpleNamespace(
            is_sequence_parallel=False,
            tp_size=8,
            ep_size=8,
            pcp_size=1,
            skip_final_all_reduce=False,
        ),
    )
    res = h.try_apply(
        runner,
        fused,
        None,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=None,
        fused_output_is_reduced=False,
    )
    assert res is None
    assert waited2 == [True]
    assert not rt.has_pending_chunk_combine()


@pytest.mark.parametrize("raise_in_modular", [False, True])
def test_apply_quant_method_sets_and_resets_chunk_defer_pf_flags(
    raise_in_modular: bool,
):
    seen_during_call: list[tuple[bool, bool]] = []

    class _FakeModularImpl:
        def __init__(self, pf):
            self.prepare_finalize = pf

    pf = SimpleNamespace(
        supports_chunk_pipeline=lambda: True,
        supports_expert_pipeline=lambda: False,
        supports_agrs_pipeline=lambda: False,
        supports_fused_eplb=lambda: False,
        _chunk_pipeline_accumulate_shared_output=False,
        _chunk_pipeline_defer_last_combine=False,
        _chunk_pipeline_defer_separate_shared=False,
    )
    modular_impl = _FakeModularImpl(pf)

    def _forward_modular(**kw):
        seen_during_call.append(
            (
                pf._chunk_pipeline_defer_last_combine,
                pf._chunk_pipeline_defer_separate_shared,
            )
        )
        if raise_in_modular:
            raise RuntimeError("modular boom")
        return kw["x"]

    ns: dict[str, Any] = {
        "Any": Any,
        "torch": torch,
        "mk": SimpleNamespace(FusedMoEKernelModularImpl=_FakeModularImpl),
        "QuantizedActivation": type("QuantizedActivation", (), {}),
        "SharedExpertsInput": Any,
        "SharedExpertsOrder": SimpleNamespace(
            NO_OVERLAP="no_overlap",
            OUTSIDE_RUNNER_PRE="pre",
            INSIDE_RUNNER="in",
            MK_INTERNAL_OVERLAPPED="mk",
        ),
        "BaseRouter": type("BaseRouter", (), {}),
        "RoutingSimulatorRouter": type("RoutingSimulatorRouter", (), {}),
        "ZeroExpertRouter": type("ZeroExpertRouter", (), {}),
        "UnfinalizedMoEOutput": type("UnfinalizedMoEOutput", (), {}),
        "get_moe_padding_mask": lambda *a, **kw: None,
        "envs": SimpleNamespace(),
    }
    apply_quant_method = _extract_method(
        "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "MoERunner",
        "_apply_quant_method",
        ns,
    )
    runner = SimpleNamespace(
        _shared_experts=None,
        _quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(impl=modular_impl, prepare_finalize=pf),
            is_monolithic=False,
            topk_indices_dtype=torch.int32,
        ),
        _defer_last_combine_to_next_mhc=False,
        _defer_chunk_combine_separate_shared_mode=2,
        _defer_wave_add_to_next_mhc=False,
        _is_pre_engram_layer=False,
        do_naive_dispatch_combine=False,
        moe_config=SimpleNamespace(
            tp_size=8,
            is_sequence_parallel=True,
            pcp_size=1,
            is_lora_enabled=False,
            use_ep=True,
            dp_size=1,
        ),
        routed_scaling_factor=1.0,
        routed_output_transform=SimpleNamespace(),
        router=SimpleNamespace(eplb_state=None),
        routing_front=lambda _runner, rows, logits, ids: (
            torch.ones((rows.shape[0], 2)),
            torch.zeros((rows.shape[0], 2), dtype=torch.int32),
        ),
        routed_experts=SimpleNamespace(
            quant_method=SimpleNamespace(is_monolithic=False),
            forward_modular=_forward_modular,
        ),
        _maybe_apply_shared_experts=lambda *a, **kw: None,
        _supports_chunk_pipeline_accumulate_shared_output=lambda: False,
        _supports_expert_pipeline_accumulate_shared_output=lambda: False,
        _can_defer_chunk_combine_separate_shared=lambda *, accumulated_shared: True,
        supports_padded_output_rows=lambda: False,
    )
    x = torch.randn((8, 32), dtype=torch.bfloat16)
    logits = torch.randn((8, 4), dtype=torch.bfloat16)
    if raise_in_modular:
        with pytest.raises(RuntimeError, match="modular boom"):
            apply_quant_method(
                runner,
                x,
                logits,
                None,
                None,
                combine_shared_output=False,
            )
    else:
        shared_out, out = apply_quant_method(
            runner,
            x,
            logits,
            None,
            None,
            combine_shared_output=False,
        )
        assert shared_out is None
        assert out is x

    assert seen_during_call == [(True, True)]
    assert pf._chunk_pipeline_defer_last_combine is False
    assert pf._chunk_pipeline_defer_separate_shared is False


def test_capture_aux_hidden_stream_flushes_pending_before_reading_tail():
    M, D, R = 640, 32, 3
    ready_rows = 320
    rt = _make_pending_runtime()

    model_ns: dict[str, Any] = {
        "torch": torch,
        "attn_res": _reference_attn_res,
        "flush_pending_chunk_combine": rt.flush_pending_chunk_combine,
        "get_pp_group": lambda: SimpleNamespace(is_last_rank=True),
    }
    capture_aux = _extract_method(
        "vllm/models/kimi_k3/nvidia/model.py",
        "KimiLinearModel",
        "_capture_aux_hidden_stream",
        model_ns,
    )

    prefix = torch.randn((M, D), dtype=torch.bfloat16)
    mlp_truth = torch.randn((M, D), dtype=torch.bfloat16)
    mlp_out = mlp_truth.clone()
    mlp_out[ready_rows:] = float("nan")
    blocks = torch.randn((M, R, D), dtype=torch.bfloat16)

    waited: list[bool] = []
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=mlp_out.data_ptr(),
            ready_rows=ready_rows,
            done_event=SimpleNamespace(
                wait=lambda: (
                    waited.append(True),
                    mlp_out[ready_rows:].copy_(mlp_truth[ready_rows:]),
                )
            ),
            keepalive=(mlp_out,),
        )
    )
    model_stub = SimpleNamespace(_aux_attn_res_stream=False, use_attn_res=True)
    aux = capture_aux(model_stub, 5, prefix, mlp_out, blocks)
    assert waited == [True]
    assert not rt.has_pending_chunk_combine()
    assert not torch.isnan(aux).any()
    assert torch.equal(aux, prefix + mlp_truth)
