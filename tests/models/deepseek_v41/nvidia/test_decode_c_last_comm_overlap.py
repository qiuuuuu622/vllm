# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 EP24 Decode C(last) comm GreenCtx routing,
chained UNCHAIN_COMBINE=0 L2 prefetch deferral, asymmetric comm SM capping,
and compute-GreenCtx L2Prefetch stream/bucket pre-build (engine/vllm#41).

Covers:
1. `VLLM_FLASHINFER_RDMA_C_LAST_STREAM=comm` under mandatory `UNCHAIN_COMBINE=0`
   (zero concurrent combines / zero RoCEv2 ECN incast):
   - Shared 32-SM comm GreenCtx (`comm_disjoint=False`, `SPLIT_SHARED_EXPERTS=0`):
     `C(last)` runs on `disp_stream` after explicit `wait:c0, wait:c1`,
     `want_decode_defer` stays active, and `compute_stream` does not stall on
     redundant `wait:c1`.
   - Disjoint comm GreenCtx (`comm_disjoint=True`, e.g. `8/24` or `16/16`):
     `C(last)` runs on `comb_stream` in strict FIFO order after `C(0..N-2)`,
     with `want_decode_defer` active and 0-ULP parity.
   - Safe fallback when `buf[-1].combine_num_sms > pipeline_comb_green_sms` or
     `pipeline_comb_green_sms is None` (prevents SM120 cooperative launch error).
2. Primary `c_last_stream` (`C_LAST_STREAM=auto`, `108-SM`) decode deferral:
   - `c_last_stream` still waits on `c1` before launching `C(2)`, while
     `compute_stream` skips redundant `wait:c1` so next-layer read-only
     `L2Prefetch` can fill the `C(1)` tail gap right after `MoE(2)`.
3. Pre-Engram `engram_wkv` callback under chained shared `C_LAST_STREAM=comm`:
   - `engram_wkv` overlaps on `compute_stream` before `wait:c2`, while
     `SPLIT_SHARED_EXPERTS=1` still safely disables split shared on Engram layers.
4. `all2all_utils.py` & `model.py` wiring invariants:
   - Capping `buf[N-1].combine_num_sms` to active comm GreenCtx partition
     (`32` shared / `24` disjoint) under `C_LAST_STREAM=comm`.
   - Upgrading Pre-Engram `slot_id=N` `combine_num_sms` to
     `min(full_sms, pipeline_comb_green_sms)`.
   - Pre-building both `L2Prefetch` buckets (`<= max_rows` and `> max_rows`)
     and reusing idle `gctx.compute_stream` under `VLLM_DSV41_L2_PREFETCH_STREAM=1`.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.models.deepseek_v41.nvidia.test_pre_engram_c_last_comm_ctx import (
    _ENVS,
    _RDMA,
    _as_cuda_like,
    _FakeEvent,
    _FakeRdmaBuffer,
    _FakeStream,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _run_3wave_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    c_last_stream_mode: str = "auto",
    comm_disjoint: bool = True,
    comm_green_sms: int = 32,
    comb_green_sms: int | None = 16,
    last_comb_sms: int = 108,
    pre_engram_comm_ctx: bool = False,
    is_pre_engram_layer: bool = False,
    with_engram_cb: bool = False,
    unchain: str = "0",
    defer_decode: bool = True,
    split_shared_env: bool = False,
) -> dict[str, Any]:
    timeline: list[tuple[str, str]] = []
    cur_stream = ["compute"]

    compute_s = _FakeStream("compute", timeline)
    disp_s = _FakeStream("disp", timeline)
    comb_s = _FakeStream("comb", timeline)
    moe_s = _FakeStream("moe", timeline)
    c_last_s = _FakeStream("c_last", timeline)

    @contextmanager
    def _fake_stream_ctx(s: _FakeStream):
        prev = cur_stream[0]
        cur_stream[0] = s.name
        try:
            yield
        finally:
            cur_stream[0] = prev

    orig_split = _RDMA.split_wave_counts_topk_ids
    orig_add = _RDMA._add_wave_combine_outputs

    def _cpu_split(t_ids, n_local, wave_counts, g2p=None):
        return orig_split(
            t_ids.as_subclass(torch.Tensor),
            n_local,
            wave_counts,
            g2p.as_subclass(torch.Tensor) if g2p is not None else None,
        )

    def _cpu_add(out_t, stages):
        return orig_add(
            out_t.as_subclass(torch.Tensor),
            tuple(s.as_subclass(torch.Tensor) for s in stages),
        )

    monkeypatch.setattr(_RDMA, "split_wave_counts_topk_ids", _cpu_split)
    monkeypatch.setattr(_RDMA, "_add_wave_combine_outputs", _cpu_add)
    monkeypatch.setattr(_RDMA, "current_stream", lambda: compute_s)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    _FakeEvent._default_timeline = timeline
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        _RDMA,
        "current_platform",
        SimpleNamespace(is_cpu=lambda: True, is_cuda=lambda: False),
    )
    monkeypatch.setattr(
        _RDMA.FlashInferRdmaPrepareAndFinalize,
        "_record_stream",
        staticmethod(lambda t, s: None),
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", c_last_stream_mode)
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX",
        "1" if pre_engram_comm_ctx else "0",
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", unchain)
    monkeypatch.setenv(
        "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "2" if defer_decode else "0"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED", "0")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1" if split_shared_env else "0"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "0")

    b0 = _FakeRdmaBuffer(
        "buf0",
        num_experts=6,
        dispatch_num_sms=12 if not comm_disjoint else 8,
        combine_num_sms=20 if not comm_disjoint else 24,
        timeline=timeline,
        cur_stream=cur_stream,
    )
    b1 = _FakeRdmaBuffer(
        "buf1",
        num_experts=6,
        dispatch_num_sms=12 if not comm_disjoint else 8,
        combine_num_sms=20 if not comm_disjoint else 24,
        timeline=timeline,
        cur_stream=cur_stream,
    )
    b2 = _FakeRdmaBuffer(
        f"buf2_{last_comb_sms}sm",
        num_experts=6,
        dispatch_num_sms=12 if not comm_disjoint else 8,
        combine_num_sms=last_comb_sms,
        timeline=timeline,
        cur_stream=cur_stream,
    )

    pf = _RDMA.FlashInferRdmaPrepareAndFinalize(
        buffers=(b0, b1, b2),
        max_tokens_per_rank=8,
        num_dispatchers=1,
        expert_pipeline=True,
        pipeline_comm_stream=disp_s,
        pipeline_combine_stream=comb_s,
        pipeline_moe_stream=moe_s,
        pipeline_moe_green_sms=156,
        pipeline_comm_green_sms=comm_green_sms,
        pipeline_comb_green_sms=comb_green_sms,
        pipeline_last_combine_stream=c_last_s,
        pipeline_wave_local_counts=(6, 6, 6),
        pipeline_comm_disjoint=comm_disjoint,
    )
    pf._ensure_wave_events(3)
    for wi in range(3):
        pf._ev_wave_d[wi].name = f"d{wi}"
        pf._ev_wave_moe[wi].name = f"m{wi}"
        pf._ev_wave_c[wi].name = f"c{wi}"
    pf._ev_prep_done = _FakeEvent("prep", timeline)
    pf._ev_moe_entry = _FakeEvent("moe_entry", timeline)
    pf._expert_pipeline_pre_engram_layer = is_pre_engram_layer
    pf._expert_pipeline_defer_last_combine = defer_decode

    from tests.models.deepseek_v41.nvidia.test_pre_engram_c_last_comm_ctx import (
        _FakeExperts,
    )

    _RDMA.flush_pending_chunk_combine()
    _RDMA.pop_pending_post_moe1_overlap()
    if with_engram_cb:
        _RDMA.register_pending_post_moe1_overlap(
            lambda: timeline.append((cur_stream[0], "engram_wkv"))
        )

    gen = torch.Generator().manual_seed(4101)
    a1 = _as_cuda_like(torch.randn((4, 4096), generator=gen, dtype=torch.bfloat16))
    topk_ids = _as_cuda_like(
        torch.tensor(
            [[0, 6, 12, 17], [1, 7, 13, 16], [2, 8, 14, 15], [3, 9, 10, 12]],
            dtype=torch.int32,
        )
    )
    topk_weights = _as_cuda_like(torch.full((4, 4), 0.25, dtype=torch.float32))
    out = _as_cuda_like(torch.zeros((4, 4096), dtype=torch.bfloat16))
    experts = _FakeExperts(timeline, cur_stream)

    res = pf.run_expert_pipeline(
        output=out,
        a1=a1,
        w1=torch.empty(0),
        w2=torch.empty(0),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation="silu",
        global_num_experts=18,
        local_num_experts=18,
        expert_map=None,
        fused_experts=experts,
    )
    has_deferred = _RDMA.has_pending_chunk_combine()
    _RDMA.flush_pending_chunk_combine()
    return {
        "output": res.as_subclass(torch.Tensor).clone(),
        "timeline": timeline,
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "has_deferred": has_deferred,
    }


def test_chained_shared_comm_c_last_without_split_shared_and_strict_ecn_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With UNCHAIN_COMBINE=0 and SPLIT_SHARED_EXPERTS=0, C_LAST_STREAM=comm on
    a shared 32-SM comm GreenCtx routes non-Engram C(last) onto disp_stream
    strictly after wait:c0 & wait:c1 (zero concurrent combines / zero ECN)."""
    base = _run_3wave_case(
        monkeypatch,
        c_last_stream_mode="auto",
        comm_disjoint=False,
        comm_green_sms=32,
        comb_green_sms=32,
        last_comb_sms=108,
    )
    opt = _run_3wave_case(
        monkeypatch,
        c_last_stream_mode="comm",
        comm_disjoint=False,
        comm_green_sms=32,
        comb_green_sms=32,
        last_comb_sms=32,
        split_shared_env=False,
    )

    assert torch.equal(opt["output"], base["output"])
    assert opt["b2"].combine_calls == ["disp"]
    assert opt["has_deferred"] is True

    tl = opt["timeline"]
    c2_idx = tl.index(("disp", "C:buf2_32sm"))
    assert tl.index(("disp", "wait:m2")) < c2_idx
    assert tl.index(("disp", "wait:c0")) < c2_idx
    assert tl.index(("disp", "wait:c1")) < c2_idx
    # compute_stream must NOT stall on redundant wait:c1 before L+1 L2Prefetch.
    assert ("compute", "wait:m2") in tl
    assert ("compute", "wait:c1") not in tl
    assert tl.index(("compute", "wait:m2")) < tl.index(("compute", "wait:c2"))


def test_chained_disjoint_comm_c_last_routes_all_layers_to_comb_stream_fifo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under disjoint comm GreenCtx (e.g. 8/24), C_LAST_STREAM=comm with
    UNCHAIN_COMBINE=0 routes all non-Engram layers' C(last) onto comb_stream
    in FIFO order behind C(0)/C(1), with decode deferral active."""
    base = _run_3wave_case(
        monkeypatch,
        c_last_stream_mode="auto",
        comm_disjoint=True,
        comm_green_sms=32,
        comb_green_sms=24,
        last_comb_sms=108,
    )
    opt = _run_3wave_case(
        monkeypatch,
        c_last_stream_mode="comm",
        comm_disjoint=True,
        comm_green_sms=32,
        comb_green_sms=24,
        last_comb_sms=24,
    )

    assert torch.equal(opt["output"], base["output"])
    assert opt["b0"].combine_calls == ["comb"]
    assert opt["b1"].combine_calls == ["comb"]
    assert opt["b2"].combine_calls == ["comb"]
    assert opt["has_deferred"] is True

    tl = opt["timeline"]
    c0_idx = tl.index(("comb", "C:buf0"))
    c1_idx = tl.index(("comb", "C:buf1"))
    c2_idx = tl.index(("comb", "C:buf2_24sm"))
    assert c0_idx < c1_idx < c2_idx
    assert ("compute", "wait:c1") not in tl
    assert tl.index(("compute", "wait:m2")) < tl.index(("compute", "wait:c2"))


@pytest.mark.parametrize(
    ("last_comb_sms", "comb_green_sms"),
    [(32, 24), (24, None)],
)
def test_disjoint_comm_c_last_safe_fallback_when_oversized_or_unbounded(
    monkeypatch: pytest.MonkeyPatch,
    last_comb_sms: int,
    comb_green_sms: int | None,
) -> None:
    """Prevent SM120 cudaErrorCooperativeLaunchTooLarge if buf[-1] exceeds
    disjoint comb_ctx SMs or comb_green_sms is unknown."""
    res = _run_3wave_case(
        monkeypatch,
        c_last_stream_mode="comm",
        comm_disjoint=True,
        comm_green_sms=32,
        comb_green_sms=comb_green_sms,
        last_comb_sms=last_comb_sms,
    )
    assert res["b2"].combine_calls == ["c_last"]
    assert res["has_deferred"] is True


def test_primary_c_last_decode_defer_skips_redundant_compute_wait_c1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default 16/16/108 primary c_last_stream still synchronizes c_last behind
    c1, while compute_stream skips redundant wait:c1 so next-layer L2Prefetch
    can launch right after MoE(2) during the C(1) tail gap."""
    res = _run_3wave_case(
        monkeypatch,
        c_last_stream_mode="auto",
        comm_disjoint=True,
        comm_green_sms=32,
        comb_green_sms=16,
        last_comb_sms=108,
        defer_decode=True,
    )
    tl = res["timeline"]
    assert res["b2"].combine_calls == ["c_last"]
    assert res["has_deferred"] is True
    c2_idx = tl.index(("c_last", "C:buf2_108sm"))
    assert tl.index(("c_last", "wait:m2")) < c2_idx
    assert tl.index(("c_last", "wait:c1")) < c2_idx
    assert ("compute", "wait:c1") not in tl
    assert tl.index(("compute", "wait:m2")) < tl.index(("compute", "wait:c2"))


def test_chained_shared_comm_c_last_handles_pre_engram_wkv_overlap_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even with PRE_ENGRAM_C_LAST_COMM_CTX=0, chained shared C_LAST_STREAM=comm
    routes Pre-Engram C(last) onto 32-SM disp_stream and overlaps engram_wkv on
    compute_stream right after wait:m2 and strictly before wait:c2."""
    res = _run_3wave_case(
        monkeypatch,
        c_last_stream_mode="comm",
        comm_disjoint=False,
        comm_green_sms=32,
        comb_green_sms=32,
        last_comb_sms=32,
        pre_engram_comm_ctx=False,
        is_pre_engram_layer=True,
        with_engram_cb=True,
        defer_decode=True,
    )
    tl = res["timeline"]
    assert res["b2"].combine_calls == ["disp"]
    assert res["has_deferred"] is True
    idx_c2 = tl.index(("disp", "C:buf2_32sm"))
    idx_wkv = tl.index(("compute", "engram_wkv"))
    idx_wait_c2 = tl.index(("compute", "wait:c2"))
    assert tl.index(("disp", "wait:c0")) < idx_c2
    assert tl.index(("disp", "wait:c1")) < idx_c2
    assert idx_c2 < idx_wkv < idx_wait_c2
    assert ("compute", "wait:c1") not in tl


def test_plan_disjoint_comm_group_sms_asymmetric_12_20_and_8_24() -> None:
    """Verify SM120 8-SM alignment behavior for asymmetric comm splits inside
    the lossless 32/156 GreenCtx budget."""
    spec = importlib.util.spec_from_file_location(
        "vllm_cuda_green_ctx_direct",
        _REPO_ROOT / "vllm/utils/cuda_green_ctx.py",
    )
    assert spec is not None and spec.loader is not None
    src = (_REPO_ROOT / "vllm/utils/cuda_green_ctx.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Extract pure-Python helper functions without importing driver/vllm runtime.
    wanted = {
        "get_sm_count_constraint",
        "plan_disjoint_comm_group_sms",
    }
    mod_ast = ast.Module(
        body=[
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in wanted
        ],
        type_ignores=[],
    )
    ns: dict[str, Any] = {}
    exec(compile(mod_ast, "cuda_green_ctx.py", "exec"), ns)
    plan = ns["plan_disjoint_comm_group_sms"]

    assert plan(32, disp_sms=16, comb_sms=16, major=12, minor=0) == (16, 16)
    assert plan(32, disp_sms=8, comb_sms=24, major=12, minor=0) == (8, 24)
    # 12/20 overflows 8-SM ceil alignment (16+24=40>32),
    # preserving comb>disp as (8, 24).
    assert plan(32, disp_sms=12, comb_sms=20, major=12, minor=0) == (8, 24)


def test_all2all_utils_and_model_l2_prefetch_wiring_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify syntax, C_LAST_STREAM=comm SM capping in all2all_utils.py, and
    L2Prefetch pre-build + compute-GreenCtx side-stream selection in model.py."""
    a2a_src = (
        _REPO_ROOT / "vllm/model_executor/layers/fused_moe/all2all_utils.py"
    ).read_text(encoding="utf-8")
    ast.parse(a2a_src)
    assert "c_last_stream_mode = envs.VLLM_FLASHINFER_RDMA_C_LAST_STREAM" in a2a_src
    assert 'c_last_stream_mode == "comm"' in a2a_src
    assert "last_wave_comb_sms = max(1, min(full_sms, comm_c_last_cap))" in a2a_src
    assert (
        "pre_engram_comb_sms = max(\n"
        "                        1, min(full_sms, pipeline_comb_green_sms)\n"
        "                    )"
        in a2a_src
        or "min(full_sms, pipeline_comb_green_sms)" in a2a_src
    )

    model_src = (_REPO_ROOT / "vllm/models/deepseek_v41/nvidia/model.py").read_text(
        encoding="utf-8"
    )
    model_tree = ast.parse(model_src)
    assert "self._prepare_c_last_l2_prefetch()" in model_src
    assert "def _resolve_l2_prefetch_side_stream(" in model_src
    assert "def _prepare_c_last_l2_prefetch(" in model_src

    # Execute the extracted _resolve_l2_prefetch_side_stream helper directly.
    layer_cls = next(
        node
        for node in model_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4DecoderLayer"
    )
    resolve_fn_node = next(
        node
        for node in layer_cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_resolve_l2_prefetch_side_stream"
    )
    fn_mod = ast.Module(body=[resolve_fn_node], type_ignores=[])
    fake_compute_stream = SimpleNamespace(tag="green_compute_stream")
    fake_fallback_streams: list[Any] = []

    class _FakeTorchCuda:
        @staticmethod
        def Stream(device: Any) -> Any:
            s = SimpleNamespace(tag="dedicated_stream", device=device)
            fake_fallback_streams.append(s)
            return s

    fake_green_mod = types.ModuleType("vllm.utils.cuda_green_ctx")
    fake_green_mod.get_comm_compute_green_ctx = (  # type: ignore[attr-defined]
        lambda _dev: SimpleNamespace(compute_stream=fake_compute_stream)
    )
    monkeypatch.setitem(sys.modules, "vllm.utils.cuda_green_ctx", fake_green_mod)

    ns: dict[str, Any] = {
        "envs": _ENVS,
        "torch": SimpleNamespace(cuda=_FakeTorchCuda, device=torch.device),
    }
    exec(compile(fn_mod, "model.py", "exec"), ns)
    resolve_fn = ns["_resolve_l2_prefetch_side_stream"]

    class _DummyLayer:
        _shared_pf_streams: dict[int, Any] = {}

    dummy = _DummyLayer()
    dev = SimpleNamespace(index=0)

    # UNCHAIN_COMBINE=0 (mandatory EP24): reuses idle 156-SM compute GreenCtx stream.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "auto")
    assert resolve_fn(dummy, dev) is fake_compute_stream

    # UNCHAIN_COMBINE=1 + C_LAST_STREAM=auto (C_last runs on moe_stream): must NOT
    # reuse gctx.compute_stream (would serialize L2Prefetch behind C_last).
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "auto")
    s_fallback = resolve_fn(dummy, dev)
    assert s_fallback is not fake_compute_stream
    assert s_fallback.tag == "dedicated_stream"

    # UNCHAIN_COMBINE=1 + C_LAST_STREAM=comm (C_last on comm GreenCtx): safe to reuse.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    assert resolve_fn(dummy, dev) is fake_compute_stream


def test_prepare_and_launch_c_last_l2_prefetch_cg_safe_both_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_prepare_c_last_l2_prefetch eagerly builds bucket 0 (<= max_rows) and
    bucket 1 (> max_rows) plus side-stream events outside CG capture so FULL CG
    capture launches TMA L2Prefetch on gctx.compute_stream for ALL buckets."""
    model_src = (_REPO_ROOT / "vllm/models/deepseek_v41/nvidia/model.py").read_text(
        encoding="utf-8"
    )
    model_tree = ast.parse(model_src)
    layer_cls = next(
        node
        for node in model_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4DecoderLayer"
    )
    methods = {
        node.name: node
        for node in layer_cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in (
            "_resolve_l2_prefetch_side_stream",
            "_prepare_c_last_l2_prefetch",
            "_launch_c_last_l2_prefetch",
        )
    }

    capturing = [False]
    launched: list[tuple[str, int]] = []
    cur_s_name = ["compute"]

    class _FakeStreamObj:
        def __init__(self, name: str) -> None:
            self.name = name
            self.waits: list[Any] = []

        def wait_event(self, ev: Any) -> None:
            self.waits.append(ev)

    cur_stream_obj = _FakeStreamObj("compute")
    green_compute_stream = _FakeStreamObj("green_compute")

    @contextmanager
    def _stream_ctx(s: _FakeStreamObj):
        prev = cur_s_name[0]
        cur_s_name[0] = s.name
        try:
            yield
        finally:
            cur_s_name[0] = prev

    class _FakeEv:
        def __init__(self) -> None:
            self.recorded_on: list[str] = []

        def record(self, s: _FakeStreamObj) -> None:
            self.recorded_on.append(s.name)

    class _FakeL2Prefetch:
        def __init__(self, tensors: list[Any], device: Any) -> None:
            self.num_chunks = len(tensors)
            self._addrs = SimpleNamespace(device=device)
            self._tag = tensors[0].tag

        def launch(self) -> None:
            launched.append((cur_s_name[0], self._tag))

    fake_l2_mod = types.ModuleType("vllm.model_executor.kernels.l2_prefetch")
    fake_l2_mod.L2Prefetch = _FakeL2Prefetch  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.l2_prefetch", fake_l2_mod
    )

    fake_gemv_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    fake_gemv_mod.SM12X_DECODE_GEMV = SimpleNamespace(max_rows=24)  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.decode_gemv", fake_gemv_mod
    )

    fake_green_mod = types.ModuleType("vllm.utils.cuda_green_ctx")
    fake_green_mod.get_comm_compute_green_ctx = (  # type: ignore[attr-defined]
        lambda _dev: SimpleNamespace(compute_stream=green_compute_stream)
    )
    monkeypatch.setitem(sys.modules, "vllm.utils.cuda_green_ctx", fake_green_mod)

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        is_current_stream_capturing=lambda: capturing[0],
        current_stream=lambda: cur_stream_obj,
        stream=_stream_ctx,
        Event=_FakeEv,
        Stream=lambda _dev: _FakeStreamObj("dedicated"),
    )
    ns: dict[str, Any] = {
        "envs": _ENVS,
        "torch": SimpleNamespace(
            cuda=fake_cuda,
            device=lambda *_a: SimpleNamespace(index=0),
            accelerator=SimpleNamespace(current_device_index=lambda: 0),
        ),
        "current_platform": SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda fam: fam == 120,
        ),
    }
    exec(
        compile(
            ast.Module(body=list(methods.values()), type_ignores=[]),
            "model.py",
            "exec",
        ),
        ns,
    )

    class _FakeLayer:
        _shared_pf_streams: dict[int, Any] = {}
        weight_prefetch = None
        ampere_mhc = True
        fuse_mhc_all_reduce = False
        use_sequence_parallel = False
        token_parallel = False

        _resolve_l2_prefetch_side_stream = ns["_resolve_l2_prefetch_side_stream"]
        _prepare_c_last_l2_prefetch = ns["_prepare_c_last_l2_prefetch"]
        _launch_c_last_l2_prefetch = ns["_launch_c_last_l2_prefetch"]

        def _collect_attn_prefetch_tensors(self, num_tokens: int) -> list[Any]:
            return [SimpleNamespace(device=SimpleNamespace(index=0), tag=num_tokens)]

    monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "2")
    monkeypatch.setenv("VLLM_DSV41_L2_PREFETCH_STREAM", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", "0")

    layer = _FakeLayer()
    layer._prepare_c_last_l2_prefetch()
    assert set(layer._l2_prefetch_tables.keys()) == {0, 1}
    assert layer._l2_prefetch_stream is green_compute_stream

    # Enter simulated FULL CG capture: BOTH bucket 0 (T=16) and bucket 1 (T=320)
    # launch cleanly on green_compute_stream without returning None.
    capturing[0] = True
    ev0 = layer._launch_c_last_l2_prefetch(16)
    ev1 = layer._launch_c_last_l2_prefetch(320)
    assert ev0 is layer._l2_pf_done_ev
    assert ev1 is layer._l2_pf_done_ev
    assert launched == [("green_compute", 24), ("green_compute", 25)]


def test_all2all_utils_c_last_comm_caps_and_pre_engram_comb_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute all2all_utils.maybe_make_prepare_finalize to verify:
    1) C_LAST_STREAM=comm + EXACT_ASYM_SHARED_COMM=1 (12/20, FULL_SMS=108):
       buf[0..1] get D=12/C=20, buf[2] capped to D=12/C=32; PRE_ENGRAM_C_LAST_COMM_CTX=1
       reuses buf[2] with zero extra slot_id=3 handle.
    2) C_LAST_STREAM=comm + disjoint 8/24 (FULL_SMS=108):
       buf[0..1] get D=8/C=24, buf[2] capped to D=8/C=24.
    3) C_LAST_STREAM=auto + EXACT_ASYM_SHARED_COMM=1 (12/20, FULL_SMS=108) +
       PRE_ENGRAM_C_LAST_COMM_CTX=1: buf[2] stays 108 SMs while Pre-Engram
       slot_id=3 receives full 32 SMs (min(full_sms, pipeline_comb_green_sms)).
    """
    # Load plan_disjoint_comm_group_sms cleanly for our mock cuda_green_ctx module.
    gctx_src = (_REPO_ROOT / "vllm/utils/cuda_green_ctx.py").read_text(encoding="utf-8")
    gctx_tree = ast.parse(gctx_src)
    gctx_ns: dict[str, Any] = {}
    exec(
        compile(
            ast.Module(
                body=[
                    n
                    for n in gctx_tree.body
                    if isinstance(n, ast.FunctionDef)
                    and n.name
                    in {"get_sm_count_constraint", "plan_disjoint_comm_group_sms"}
                ],
                type_ignores=[],
            ),
            "cuda_green_ctx.py",
            "exec",
        ),
        gctx_ns,
    )
    plan_disjoint = gctx_ns["plan_disjoint_comm_group_sms"]

    captured_green_calls: list[dict[str, Any]] = []
    captured_handles: list[dict[str, Any]] = []

    class _FakeGreenCtx:
        def __init__(
            self, comm_sms: int, compute_sms: int, disjoint: tuple[int, ...] = ()
        ):
            self.comm_sms = comm_sms
            self.compute_sms = compute_sms
            self.disjoint_comm_sms = disjoint
            self.has_disjoint_comm_ctxs = len(disjoint) >= 2
            self.comm_stream = SimpleNamespace(name="comm_s")
            self.compute_stream = SimpleNamespace(name="compute_s")
            self.disjoint_comm_streams = tuple(
                SimpleNamespace(name=f"disj_{i}") for i in range(len(disjoint))
            )

    def _fake_create_green_ctx(
        *,
        comm_sms: int,
        comm_group_sms: tuple[int, ...] | None = None,
        force_enable: bool = False,
    ) -> _FakeGreenCtx:
        del force_enable
        captured_green_calls.append(
            {"comm_sms": comm_sms, "comm_group_sms": comm_group_sms}
        )
        if comm_group_sms:
            return _FakeGreenCtx(comm_sms, 188 - comm_sms, comm_group_sms)
        return _FakeGreenCtx(comm_sms, 188 - comm_sms)

    # Lightweight stubs for all2all_utils top-level imports when CPU-only.
    def _resolve_disjoint(
        total: int,
        *,
        disp_sms: int | None = None,
        comb_sms: int | None = None,
        device: Any = None,
    ) -> Any:
        del device
        return plan_disjoint(
            total, disp_sms=disp_sms, comb_sms=comb_sms, major=12, minor=0
        )

    passthrough_key = (
        "vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough"
    )
    stub_mods: dict[str, Any] = {
        "vllm.config": SimpleNamespace(
            get_current_vllm_config=lambda: SimpleNamespace(
                parallel_config=SimpleNamespace(use_ubatching=False)
            )
        ),
        passthrough_key: SimpleNamespace(PassThroughPrepareAndFinalize=Any),
        "vllm.utils.cuda_green_ctx": SimpleNamespace(
            resolve_disjoint_comm_group_sms=_resolve_disjoint,
            maybe_create_comm_compute_green_ctx=_fake_create_green_ctx,
            get_or_create_compute_aux_stream=lambda: None,
            get_or_create_comm_green_streams=lambda count=2, priority=-1: (
                SimpleNamespace(name="comm0"),
                SimpleNamespace(name="comm1"),
            ),
        ),
    }
    for name, mod_obj in stub_mods.items():
        if name not in sys.modules or name == "vllm.utils.cuda_green_ctx":
            monkeypatch.setitem(sys.modules, name, mod_obj)
    if "vllm.distributed" in sys.modules:
        monkeypatch.setattr(
            sys.modules["vllm.distributed"], "GroupCoordinator", Any, raising=False
        )
        monkeypatch.setattr(
            sys.modules["vllm.distributed"],
            "get_ep_group",
            lambda: None,
            raising=False,
        )
    else:
        monkeypatch.setitem(
            sys.modules,
            "vllm.distributed",
            SimpleNamespace(GroupCoordinator=Any, get_ep_group=lambda: None),
        )
    monkeypatch.setattr(
        sys.modules["vllm.utils"],
        "cuda_green_ctx",
        stub_mods["vllm.utils.cuda_green_ctx"],
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["vllm.utils.math_utils"],
        "cdiv",
        lambda a, b: (a + b - 1) // b,
        raising=False,
    )
    for attr in ("FusedMoEConfig", "FusedMoEParallelConfig"):
        monkeypatch.setattr(
            sys.modules["vllm.model_executor.layers.fused_moe.config"],
            attr,
            Any,
            raising=False,
        )
    monkeypatch.setattr(
        sys.modules["vllm.model_executor.layers.fused_moe.modular_kernel"],
        "FusedMoEPrepareAndFinalize",
        Any,
        raising=False,
    )
    pf_pkg = sys.modules["vllm.model_executor.layers.fused_moe.prepare_finalize"]
    for attr in (
        "AllToAllBatchedPrepareAndFinalize",
        "BatchedPrepareAndFinalize",
        "make_moe_prepare_and_finalize_naive_dp_ep",
        "make_moe_prepare_and_finalize_no_dp_ep",
    ):
        monkeypatch.setattr(pf_pkg, attr, Any, raising=False)

    mod_name = "vllm.model_executor.layers.fused_moe.all2all_utils_test_v41"
    spec = importlib.util.spec_from_file_location(
        mod_name,
        _REPO_ROOT / "vllm/model_executor/layers/fused_moe/all2all_utils.py",
    )
    assert spec is not None and spec.loader is not None
    a2a_mod = importlib.util.module_from_spec(spec)
    a2a_mod.__package__ = "vllm.model_executor.layers.fused_moe"
    monkeypatch.setitem(sys.modules, mod_name, a2a_mod)
    spec.loader.exec_module(a2a_mod)

    monkeypatch.setattr(
        _RDMA.FlashInferRdmaPrepareAndFinalize,
        "supports_combine_accumulate",
        staticmethod(lambda: True),
    )

    class _FakeA2A:
        world_size = 24

        def get_handle(self, args: dict[str, Any]) -> Any:
            captured_handles.append(dict(args))
            return SimpleNamespace(
                config=SimpleNamespace(
                    dispatch_num_sms=args["dispatch_num_sms"],
                    combine_num_sms=args["combine_num_sms"],
                ),
                communication_dtype="nvfp4",
                combine_reduction="nvfp4_local_partial_planned",
                dispatch_dtype="mxfp8",
                num_max_dispatch_tokens_per_rank=args[
                    "num_max_dispatch_tokens_per_rank"
                ],
            )

        def get_pipeline_comm_stream(self, priority: int = -1, slot: int = 0) -> Any:
            return SimpleNamespace(name=f"pri_slot_{slot}")

    class _FakeMoe:
        use_fi_rdma_kernels = True
        max_num_tokens = 640
        hidden_dim = 5120
        num_experts = 1152
        num_local_experts = 48
        experts_per_token = 8
        moe_parallel_config = SimpleNamespace(
            ep_rank=0,
            sp_size=1,
            is_sequence_parallel=False,
            use_passthrough_all2all=False,
            use_all2all_kernels=True,
        )

        def __getattr__(self, name: str) -> Any:
            if name.startswith("use_") and name.endswith("_kernels"):
                return False
            raise AttributeError(name)

    moe = _FakeMoe()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "3")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", "32")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX", "1"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS", "108")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "0")

    # Case 1: C_LAST_STREAM=comm + EXACT_ASYM_SHARED_COMM=1 (12/20) + PRE_ENGRAM=1
    captured_green_calls.clear()
    captured_handles.clear()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS", "12")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS", "20")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX", "1")
    pf1 = a2a_mod.maybe_make_prepare_finalize(
        moe, quant_config=None, allow_new_interface=True, all2all_manager=_FakeA2A()
    )
    assert captured_green_calls[-1]["comm_group_sms"] is None
    assert len(captured_handles) == 3  # buf[2] reused for Pre-Engram, no slot 3!
    assert captured_handles[0]["dispatch_num_sms"] == 12
    assert captured_handles[0]["combine_num_sms"] == 20
    assert captured_handles[2]["combine_num_sms"] == 32
    assert pf1._pipeline_comm_last_buffer is pf1.buffers[2]

    # Case 2: C_LAST_STREAM=comm + disjoint 8/24
    captured_green_calls.clear()
    captured_handles.clear()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS", "8")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS", "24")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX", "1")
    pf2 = a2a_mod.maybe_make_prepare_finalize(
        moe, quant_config=None, allow_new_interface=True, all2all_manager=_FakeA2A()
    )
    assert captured_green_calls[-1]["comm_group_sms"] == (8, 24)
    assert len(captured_handles) == 3
    assert captured_handles[0]["dispatch_num_sms"] == 8
    assert captured_handles[0]["combine_num_sms"] == 24
    assert captured_handles[2]["combine_num_sms"] == 24
    assert pf2._pipeline_comm_disjoint is True
    assert pf2._pipeline_comb_green_sms == 24

    # Case 3: C_LAST_STREAM=auto + EXACT_ASYM_SHARED_COMM=1 (12/20) + PRE_ENGRAM=1
    captured_green_calls.clear()
    captured_handles.clear()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS", "12")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS", "20")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "auto")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX", "1")
    pf3 = a2a_mod.maybe_make_prepare_finalize(
        moe, quant_config=None, allow_new_interface=True, all2all_manager=_FakeA2A()
    )
    assert len(captured_handles) == 4  # slot 3 allocated for Pre-Engram
    assert captured_handles[2]["combine_num_sms"] == 108
    assert captured_handles[3]["slot_id"] == 3
    assert captured_handles[3]["combine_num_sms"] == 32  # full shared comm_sms!
    assert pf3._pipeline_comm_last_buffer is not pf3.buffers[2]
