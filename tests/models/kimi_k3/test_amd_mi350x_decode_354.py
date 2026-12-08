# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for MI350X Kimi-K3.1 decode overlap, KDA FlyDSL GEMM,
and ROCm Triton/amd_kernels startup warmup (0rz/vllm#354)."""

from __future__ import annotations

import contextlib
import inspect
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.models.kimi_k3.amd import akr_kda, akr_moe, akr_prefill_warmup
from vllm.models.kimi_k3.amd.kda import (
    _KDA_IN_PROJ_FLYDSL_TILES,
    _KDA_IN_PROJ_K,
    _KDA_IN_PROJ_PADDED_N,
    _KDA_IN_PROJ_UNPADDED_LOCAL_N,
    KimiK3DeltaAttention,
    _can_align_kda_in_proj_flydsl,
    _kimi_kda_in_proj_gemm,
    _select_kda_in_proj_flydsl_tile,
)
from vllm.v1.worker.gpu.cudagraph_regimes import DispatchBreakpointProvider


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


@pytest.fixture(autouse=True)
def _macos_cpu_torch_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow importing `vllm.platforms.rocm` on CPU-only macOS PyTorch builds
    where `torch.cuda.get_device_properties` raises AssertionError instead of
    RuntimeError."""
    if not hasattr(torch._C, "_cuda_getDeviceCount"):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *a, **kw: SimpleNamespace(gcnArchName=""),
        )


class _TraceEvent:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self._log = log

    def record(self, stream: Any = None) -> None:
        sname = getattr(stream, "name", str(stream))
        self._log.append(f"record:{self.name}@{sname}")

    def wait(self, stream: Any = None) -> None:
        sname = getattr(stream, "name", str(stream))
        self._log.append(f"wait:{self.name}@{sname}")


class _TraceStream:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self._log = log

    def wait_stream(self, other: Any) -> None:
        self._log.append(f"wait_stream:{self.name}<-{getattr(other, 'name', other)}")


def _make_stream_ctx(active: list[str]):
    @contextlib.contextmanager
    def _stream_ctx(stream: Any):
        prev = active[-1]
        active.append(getattr(stream, "name", str(stream)))
        try:
            yield
        finally:
            active.pop()
            assert active[-1] == prev

    return _stream_ctx


def test_router_overlap_env_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM", raising=False)
    monkeypatch.delenv("VLLM_KIMI_AKR_SHARED_AT", raising=False)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe.envs.VLLM_BATCH_INVARIANT", False
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_switch.on", lambda name: True)

    assert akr_moe.router_overlap_enabled() is False

    monkeypatch.setenv("VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM", "1")
    assert akr_moe.router_overlap_enabled() is True

    monkeypatch.setenv("VLLM_KIMI_AKR_SHARED_AT", "start")
    assert akr_moe.router_overlap_enabled() is False

    monkeypatch.setenv("VLLM_KIMI_AKR_SHARED_AT", "experts")
    assert akr_moe.router_overlap_enabled() is True

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe.envs.VLLM_BATCH_INVARIANT", True
    )
    assert akr_moe.router_overlap_enabled() is False


def test_akr_moe_prepare_disables_xcd_local_and_preallocates_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xcd_calls: list[tuple[int, bool]] = []

    class _FakeMoeLib:
        def moe_weights_unsupported_reason(self, *args: Any) -> None:
            return None

        def moe_weights(self, *args: Any) -> Any:
            return SimpleNamespace(w13=torch.zeros(1, dtype=torch.uint8))

        def router_sigmoid_bias_topk_weight_reason(self, *args: Any, **kw: Any) -> None:
            return None

    class _FakeGemmLib:
        def bf16_latent_down_mxfp4_quant_weight_reason(self, *args: Any) -> None:
            return None

        def latent_down_xcd_local(
            self, dev: int, enabled: bool, *, w: torch.Tensor
        ) -> None:
            xcd_calls.append((dev, enabled))

    def _make_fake_moe() -> Any:
        routed_experts = SimpleNamespace(
            w13_weight=torch.zeros(4, 4, dtype=torch.uint8),
            w13_weight_scale=torch.zeros(4, 1, dtype=torch.uint8),
            w2_weight=torch.zeros(4, 4, dtype=torch.uint8),
            w2_weight_scale=torch.zeros(4, 1, dtype=torch.uint8),
        )
        runner = SimpleNamespace(
            routed_output_transform=SimpleNamespace(up_proj=None, norm=None),
            _tail_shardable=False,
            _up_proj_preshard=False,
            moe_config=SimpleNamespace(
                is_sequence_parallel=False, ep_size=1, experts_per_token=16
            ),
            routed_experts=routed_experts,
            routed_input_transform=SimpleNamespace(
                weight=torch.zeros(3584, 7168, dtype=torch.bfloat16)
            ),
        )
        return SimpleNamespace(
            experts=runner,
            gate=SimpleNamespace(
                weight=torch.zeros(896, 7168, dtype=torch.bfloat16),
                e_score_correction_bias=torch.zeros(896, dtype=torch.float32),
            ),
            moe_hidden_size=3584,
            _akr_state=None,
        )

    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe._moe", lambda: _FakeMoeLib())
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe._gemm", lambda: _FakeGemmLib())
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe._chain_reason",
        lambda moe, weights, r_ok, d_ok: (None, r_ok, d_ok),
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_switch.on", lambda name: True)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_switch.shared_mode", lambda: "experts"
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe.envs.VLLM_BATCH_INVARIANT", False
    )
    monkeypatch.setattr("torch.accelerator.current_device_index", lambda: 0)
    fake_events = (("e0", "e1", "e2"), ("e3", "e4", "e5"))
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe._make_overlap_events", lambda: fake_events
    )

    # Disabled by default: xcd_local untouched, no overlap events.
    monkeypatch.delenv("VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM", raising=False)
    moe_off = _make_fake_moe()
    assert akr_moe.prepare(moe_off) is True
    assert xcd_calls == []
    assert moe_off._akr_state.overlap_events is None

    # Enabled: xcd_local forced False and events preallocated.
    monkeypatch.setenv("VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM", "1")
    moe_on = _make_fake_moe()
    assert akr_moe.prepare(moe_on) is True
    assert xcd_calls == [(0, False)]
    assert moe_on._akr_state.overlap_events == fake_events


def test_akr_moe_forward_2stream_event_order_and_shared_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    active = ["main"]
    main_stream = _TraceStream("main", log)
    aux_s = _TraceStream("aux", log)
    ev_in = _TraceEvent("ev_in", log)
    ev_router = _TraceEvent("ev_router", log)
    ev_shared = _TraceEvent("ev_shared", log)

    class _FakeMoeLib:
        def router_sigmoid_bias_topk(self, *args: Any, **kw: Any) -> None:
            log.append(f"op:router@{active[-1]}")

        def moe_sort_from_aux(self, aux: Any, *, weights: Any) -> Any:
            log.append(f"op:sort@{active[-1]}")
            return SimpleNamespace(reverse_sorted=torch.zeros(1, dtype=torch.int32))

        def mxfp4_moe_experts(self, *args: Any, **kw: Any) -> torch.Tensor:
            log.append(f"op:experts@{active[-1]}")
            return torch.zeros(4, 16, dtype=torch.bfloat16)

        def allreduce_latent_rmsnorm_up_proj(self, *args: Any, **kw: Any) -> None:
            log.append(f"op:tail@{active[-1]}")

    class _FakeGemmLib:
        def bf16_latent_down_mxfp4_quant(
            self, *args: Any, **kw: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            log.append(f"op:down_quant@{active[-1]}")
            return torch.zeros(4, 8, dtype=torch.uint8), torch.zeros(
                4, 1, dtype=torch.uint8
            )

    class _FakeSharedExperts:
        enable_dbo = False
        _stream = aux_s

        def _determine_shared_experts_order(
            self, x: torch.Tensor
        ) -> SharedExpertsOrder:
            return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED

        def maybe_forward_async(self, x: torch.Tensor) -> bool:
            raise AssertionError("should chain directly on aux without second fork")

    def _shared_fn(x: torch.Tensor) -> torch.Tensor:
        log.append(f"op:shared@{active[-1]}")
        return torch.zeros_like(x)

    st = akr_moe.LayerState(
        weights=object(),
        router_ok=True,
        down_ok=True,
        tail_ok=True,
        norm_weight=torch.ones(16, dtype=torch.bfloat16),
        up_weight=torch.ones(8, 16, dtype=torch.bfloat16),
        eps=1e-6,
        hidden=16,
        topk=2,
        overlap_events=((ev_in, ev_router, ev_shared), (ev_in, ev_router, ev_shared)),
    )
    runner = SimpleNamespace(
        _akr_defer_final=True,
        _shared_experts=_FakeSharedExperts(),
        routed_input_transform=SimpleNamespace(
            weight=torch.zeros(16, 16, dtype=torch.bfloat16)
        ),
        _up_proj_shard_size=8,
    )
    moe = SimpleNamespace(
        _akr_state=st,
        experts=runner,
        gate=SimpleNamespace(
            weight=torch.zeros(8, 16, dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros(8, dtype=torch.float32),
        ),
        shared_experts=_shared_fn,
    )

    monkeypatch.setenv("VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM", "1")
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe.envs.VLLM_BATCH_INVARIANT", False
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_switch.on", lambda name: name != "SLOT_FOLD"
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_switch.shared_mode", lambda: "experts"
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe._moe", lambda: _FakeMoeLib())
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe._gemm", lambda: _FakeGemmLib())
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe._aux", lambda *a: {"buf": 1})
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe.current_stream", lambda: main_stream
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe.aux_stream", lambda: aux_s)
    monkeypatch.setattr("torch.cuda.stream", _make_stream_ctx(active))
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_runtime.latent_comm", SimpleNamespace(rank=0)
    )
    # Fail if forward tries to allocate a new CUDA event (graph-capture unsafe).
    monkeypatch.setattr(
        "torch.cuda.Event",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("Event alloc in forward")
        ),
    )

    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    out = akr_moe.forward(moe, x)
    assert out.shape == (4, 16)
    assert log == [
        "record:ev_in@main",
        "wait:ev_in@aux",
        "op:router@aux",
        "record:ev_router@aux",
        "op:down_quant@main",
        "op:shared@aux",
        "record:ev_shared@aux",
        "wait:ev_router@main",
        "op:sort@main",
        "op:experts@main",
        "wait:ev_shared@main",
        "op:tail@main",
    ]


def test_akr_moe_forward_2stream_inline_shared_and_breakable_cg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    active = ["main"]
    main_stream = _TraceStream("main", log)
    aux_s = _TraceStream("aux", log)
    ev_in = _TraceEvent("ev_in", log)
    ev_router = _TraceEvent("ev_router", log)
    ev_shared = _TraceEvent("ev_shared", log)

    class _FakeMoeLib:
        def router_sigmoid_bias_topk(self, *args: Any, **kw: Any) -> None:
            log.append(f"op:router@{active[-1]}")

        def moe_sort_from_aux(self, aux: Any, *, weights: Any) -> Any:
            return SimpleNamespace(reverse_sorted=torch.zeros(1, dtype=torch.int32))

        def mxfp4_moe_experts(self, *args: Any, **kw: Any) -> torch.Tensor:
            log.append(f"op:experts@{active[-1]}")
            return torch.zeros(4, 16, dtype=torch.bfloat16)

    class _FakeGemmLib:
        def bf16_latent_down_mxfp4_quant(
            self, *args: Any, **kw: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            log.append(f"op:down_quant@{active[-1]}")
            return torch.zeros(4, 8, dtype=torch.uint8), torch.zeros(
                4, 1, dtype=torch.uint8
            )

    st = akr_moe.LayerState(
        weights=object(),
        router_ok=True,
        down_ok=True,
        tail_ok=False,
        norm_weight=None,
        up_weight=None,
        eps=1e-6,
        hidden=16,
        topk=2,
        overlap_events=((ev_in, ev_router, ev_shared), (ev_in, ev_router, ev_shared)),
    )

    def _stock_tail(
        exp_out: torch.Tensor, shared: torch.Tensor, trunc: Any
    ) -> torch.Tensor:
        log.append(f"op:stock_tail@{active[-1]}")
        return shared

    def _shared_inline(x_in: torch.Tensor) -> torch.Tensor:
        log.append(f"op:shared_inline@{active[-1]}")
        return torch.zeros_like(x_in)

    runner = SimpleNamespace(
        _akr_defer_final=True,
        _shared_experts=None,
        routed_input_transform=SimpleNamespace(
            weight=torch.zeros(16, 16, dtype=torch.bfloat16)
        ),
        _shard_up_proj_tail=_stock_tail,
    )
    moe = SimpleNamespace(
        _akr_state=st,
        experts=runner,
        gate=SimpleNamespace(
            weight=torch.zeros(8, 16, dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros(8, dtype=torch.float32),
        ),
        shared_experts=_shared_inline,
    )

    monkeypatch.setenv("VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM", "1")
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe.envs.VLLM_BATCH_INVARIANT", False
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_switch.on", lambda name: True)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_switch.shared_mode", lambda: "inline"
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe._moe", lambda: _FakeMoeLib())
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe._gemm", lambda: _FakeGemmLib())
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe._aux", lambda *a: {"buf": 1})
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe.current_stream", lambda: main_stream
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe.aux_stream", lambda: aux_s)
    monkeypatch.setattr("torch.cuda.stream", _make_stream_ctx(active))

    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    akr_moe.forward(moe, x)
    assert log == [
        "record:ev_in@main",
        "wait:ev_in@aux",
        "op:router@aux",
        "record:ev_router@aux",
        "op:down_quant@main",
        "wait:ev_router@main",
        "op:shared_inline@main",
        "op:experts@main",
        "op:stock_tail@main",
    ]

    # Under breakable CUDA graph capture, falls back cleanly to main stream only.
    log.clear()
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_moe.BreakableCUDAGraphCapture.is_active",
        classmethod(lambda cls: True),
    )
    akr_moe.forward(moe, x)
    assert log == [
        "op:router@main",
        "op:down_quant@main",
        "op:shared_inline@main",
        "op:experts@main",
        "op:stock_tail@main",
    ]


def test_akr_moe_prewarm_warms_aux_stream_router_and_honors_max_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    active = ["main"]
    main_stream = _TraceStream("main", log)
    aux_s = _TraceStream("aux", log)
    warmed_ms: list[tuple[str, int]] = []

    class _FakeMoeLib:
        def router_aux(self, w: Any, m: int, dev: Any, **kw: Any) -> dict[str, int]:
            return {"m": m}

        def router_sigmoid_bias_topk(self, x: torch.Tensor, *a: Any, **kw: Any) -> None:
            warmed_ms.append((active[-1], x.shape[0]))

        def moe_sort_from_aux(self, aux: Any, **kw: Any) -> Any:
            return object()

        def mxfp4_moe_experts(self, *a: Any, **kw: Any) -> torch.Tensor:
            return torch.zeros(1)

    class _FakeGemmLib:
        def bf16_latent_down_mxfp4_quant(
            self, x: torch.Tensor, *a: Any, **kw: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.zeros(1), torch.zeros(1)

    st = akr_moe.LayerState(
        weights=object(),
        router_ok=True,
        down_ok=True,
        tail_ok=False,
        norm_weight=None,
        up_weight=None,
        eps=1e-6,
        hidden=16,
        topk=2,
    )
    moe = SimpleNamespace(
        _akr_state=st,
        experts=SimpleNamespace(
            routed_input_transform=SimpleNamespace(
                weight=torch.zeros(16, 16, dtype=torch.bfloat16)
            )
        ),
        gate=SimpleNamespace(
            weight=torch.zeros(8, 16, dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros(8, dtype=torch.float32),
        ),
    )

    saved_aux = dict(akr_moe._AUX)
    saved_warmed = set(akr_moe._WARMED_AUX_ROUTER)
    try:
        akr_moe._AUX.clear()
        akr_moe._WARMED_AUX_ROUTER.clear()
        monkeypatch.setenv("VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM", "1")
        monkeypatch.setenv("VLLM_KIMI_AKR_MOE_MAX_M", "128")
        monkeypatch.setattr(
            "vllm.models.kimi_k3.amd.akr_moe.envs.VLLM_BATCH_INVARIANT", False
        )
        monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_switch.on", lambda name: True)
        monkeypatch.setattr(
            "vllm.models.kimi_k3.amd.akr_switch.shared_mode", lambda: "experts"
        )
        monkeypatch.setattr(
            "vllm.models.kimi_k3.amd.akr_moe._moe", lambda: _FakeMoeLib()
        )
        monkeypatch.setattr(
            "vllm.models.kimi_k3.amd.akr_moe._gemm", lambda: _FakeGemmLib()
        )
        monkeypatch.setattr(
            "vllm.models.kimi_k3.amd.akr_moe.current_stream", lambda: main_stream
        )
        monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_moe.aux_stream", lambda: aux_s)
        monkeypatch.setattr("torch.cuda.stream", _make_stream_ctx(active))
        monkeypatch.setattr("torch.accelerator.current_device_index", lambda: 0)
        monkeypatch.setattr("torch.device", lambda *a, **kw: SimpleNamespace(index=0))
        monkeypatch.setattr(
            "torch.zeros",
            lambda *shape, **kw: torch.empty(
                shape, dtype=kw.get("dtype", torch.float32)
            ),
        )
        fake_cfg = SimpleNamespace(
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=[8, 64, 160])
        )
        monkeypatch.setattr(
            "vllm.config.get_current_vllm_config_or_none", lambda: fake_cfg
        )

        akr_moe.prewarm_capture_stream(moe)
        # 160 exceeds VLLM_KIMI_AKR_MOE_MAX_M=128 and must not be prewarmed.
        assert ("main", 160) not in warmed_ms
        assert ("aux", 160) not in warmed_ms
        for expected_m in (8, 16, 64, 128):
            assert ("main", expected_m) in warmed_ms
            assert ("aux", expected_m) in warmed_ms
        assert (0, 128) in akr_moe._WARMED_AUX_ROUTER
        assert "wait_stream:aux<-main" in log
        assert "wait_stream:main<-aux" in log

        # Second prewarm_for_tokens for already-warmed M is a no-op.
        before = len(warmed_ms)
        akr_moe.prewarm_for_tokens(moe, 64)
        assert len(warmed_ms) == before
    finally:
        akr_moe._AUX.clear()
        akr_moe._AUX.update(saved_aux)
        akr_moe._WARMED_AUX_ROUTER.clear()
        akr_moe._WARMED_AUX_ROUTER.update(saved_warmed)


def test_kda_in_proj_flydsl_tiles_and_align_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M <= 5 keeps wvSplitK_hf_sml; M > 256 keeps stock GEMM.
    for m in (0, 1, 4, 5, 257, 512):
        assert _select_kda_in_proj_flydsl_tile(m) is None

    # Every tile in 6..256 must divide N=6336 and K=7168 cleanly with zero tail.
    for m in (6, 16, 32, 64, 96, 128, 160, 192, 240, 256):
        tile = _select_kda_in_proj_flydsl_tile(m)
        assert tile is not None
        bm, bn, bk, stages, split_k, mw, nw, kw = tile
        assert _KDA_IN_PROJ_PADDED_N % bn == 0
        assert _KDA_IN_PROJ_K % bk == 0
        assert bm > 0 and stages > 0 and split_k > 0 and mw > 0 and nw > 0 and kw > 0

    cfg = SimpleNamespace(additional_config={})
    monkeypatch.setattr("vllm.models.kimi_k3.amd.kda.envs.VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.current_platform.is_rocm", lambda: True
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.rocm_aiter_ops.is_enabled", lambda: True
    )
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)

    monkeypatch.delenv("VLLM_KIMI_K3_KDA_IN_PROJ_FLYDSL", raising=False)
    assert (
        _can_align_kda_in_proj_flydsl(
            cfg,  # type: ignore[arg-type]
            _KDA_IN_PROJ_UNPADDED_LOCAL_N,
            _KDA_IN_PROJ_K,
        )
        is False
    )

    monkeypatch.setenv("VLLM_KIMI_K3_KDA_IN_PROJ_FLYDSL", "1")
    assert (
        _can_align_kda_in_proj_flydsl(
            cfg,  # type: ignore[arg-type]
            _KDA_IN_PROJ_UNPADDED_LOCAL_N,
            _KDA_IN_PROJ_K,
        )
        is True
    )

    # Specialized decode requires exact 6288 weight width -> must stay disabled.
    spec_cfg = SimpleNamespace(
        additional_config={"decode_backend": "latency_specialized"}
    )
    assert (
        _can_align_kda_in_proj_flydsl(
            spec_cfg,  # type: ignore[arg-type]
            _KDA_IN_PROJ_UNPADDED_LOCAL_N,
            _KDA_IN_PROJ_K,
        )
        is False
    )

    # Non-matching local width / hidden size -> disabled.
    assert (
        _can_align_kda_in_proj_flydsl(
            cfg,  # type: ignore[arg-type]
            3140,
            _KDA_IN_PROJ_K,
        )
        is False
    )

    # Breakpoints provider on KimiK3DeltaAttention.
    assert issubclass(KimiK3DeltaAttention, DispatchBreakpointProvider)
    off_layer = SimpleNamespace(_use_flydsl_in_proj=False)
    assert KimiK3DeltaAttention.cudagraph_warmup_breakpoints(off_layer) == ()  # type: ignore[arg-type]
    on_layer = SimpleNamespace(_use_flydsl_in_proj=True)
    expected_bps = (5, *(row[0] for row in _KDA_IN_PROJ_FLYDSL_TILES))
    assert KimiK3DeltaAttention.cudagraph_warmup_breakpoints(on_layer) == expected_bps  # type: ignore[arg-type]


def test_kda_in_proj_gemm_cpu_fallback_and_akr_kda_warmup_ncols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = torch.randn(16, 32, dtype=torch.bfloat16)
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    out = _kimi_kda_in_proj_gemm(x, w)
    torch.testing.assert_close(out, torch.nn.functional.linear(x, w))

    # On gfx950 CUDA inputs with padded (6336, 7168) weight and M=160 (C=32),
    # _kimi_kda_in_proj_gemm dispatches flydsl_hgemm with tile (96, 64, 64, ...).
    flydsl_calls: list[dict[str, Any]] = []

    def _fake_flydsl_hgemm(
        x_in: torch.Tensor, w_in: torch.Tensor, **kw: Any
    ) -> torch.Tensor:
        flydsl_calls.append(kw)
        return torch.empty(x_in.shape[0], w_in.shape[0], dtype=x_in.dtype)

    x_160 = _as_fake_cuda(
        torch.empty(_KDA_IN_PROJ_K, dtype=torch.bfloat16)
        .expand(160, _KDA_IN_PROJ_K)
        .contiguous()
    )
    # Build a lightweight fake-CUDA weight with shape (6336, 7168) via view/stride?
    # A real contiguous bf16 tensor of (6336, 7168) is ~90 MB; keep fast via empty.
    w_6336 = _as_fake_cuda(
        torch.empty((_KDA_IN_PROJ_PADDED_N, _KDA_IN_PROJ_K), dtype=torch.bfloat16)
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.kda.envs.VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.rocm_aiter_ops.is_enabled", lambda: True
    )
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda._get_flydsl_hgemm", lambda: _fake_flydsl_hgemm
    )
    out_160 = _kimi_kda_in_proj_gemm(x_160, w_6336)
    assert out_160.shape == (160, _KDA_IN_PROJ_PADDED_N)
    assert flydsl_calls == [
        {
            "block_m": 96,
            "block_n": 64,
            "block_k": 64,
            "stages": 4,
            "split_k": 2,
            "m_waves": 2,
            "n_waves": 2,
            "k_waves": 1,
            "group_m": 0,
            "policy": "ft",
        }
    ]

    seen_ncols: list[int] = []

    class _FakeKdaLib:
        def kda_decode_fb_gate_spec(
            self, proj: torch.Tensor, *a: Any, **kw: Any
        ) -> None:
            seen_ncols.append(int(proj.shape[1]))

    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_kda._lib", lambda: _FakeKdaLib())
    monkeypatch.setattr("torch.accelerator.synchronize", lambda *a, **kw: None)

    for ncols in (6288, 6336):
        seen_ncols.clear()
        fake_layer = SimpleNamespace(
            decode_conv1d_weight=torch.zeros(1),
            local_num_heads=12,
            head_dim=128,
            in_proj_qkvgfab=SimpleNamespace(weight=torch.empty(ncols, 16)),
            f_b_proj=SimpleNamespace(weight=torch.empty(1)),
            A_log=torch.empty(1),
            dt_bias=torch.empty(1),
            gate_lower_bound=-5.0,
            o_norm=SimpleNamespace(weight=torch.empty(1), eps=1e-6),
        )
        akr_kda.warm_up(fake_layer, tokens_per_seq=5)
        assert seen_ncols == [ncols, ncols]


def test_akr_prefill_warmup_runs_under_inference_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states: list[tuple[str, bool]] = []
    seen_proj_cols: list[int] = []

    def _fake_warm_indexer(dev: Any) -> None:
        states.append(("indexer", torch.is_inference_mode_enabled()))

    class _FakeKdaAttn:
        pass

    fake_layer = _FakeKdaAttn()
    fake_layer.A_log = torch.zeros(12, dtype=torch.float32)  # type: ignore[attr-defined]
    fake_layer.dt_bias = torch.zeros(1536, dtype=torch.float32)  # type: ignore[attr-defined]
    fake_layer.local_num_heads = 12  # type: ignore[attr-defined]
    fake_layer.head_dim = 128  # type: ignore[attr-defined]
    fake_layer.o_norm = SimpleNamespace(weight=torch.ones(128), eps=1e-6)  # type: ignore[attr-defined]
    fake_layer.gate_lower_bound = -5.0  # type: ignore[attr-defined]
    fake_layer.in_proj_qkvgfab = SimpleNamespace(weight=torch.empty(6336, 16))  # type: ignore[attr-defined]

    def _fake_kda_prefill(qkv: torch.Tensor, *args: Any, **kw: Any) -> None:
        states.append(("kda_prefill", torch.is_inference_mode_enabled()))
        seen_proj_cols.append(int(qkv.stride(0)))

    fake_kda_common = SimpleNamespace(
        kda_prefill=_fake_kda_prefill,
        kda_prefill_shapes=lambda: {(12, 128)},
    )
    fake_compile_watch = SimpleNamespace(arm=lambda fn: states.append(("watch", True)))
    fake_amd_kernels = SimpleNamespace(
        attention=SimpleNamespace(kda_common=fake_kda_common),
        compile_watch=fake_compile_watch,
    )

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_config.routes", lambda: frozenset({"kda"})
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_config.on", lambda r: True)
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_kda_prefill._env_on", lambda: True)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_kda_prefill._conv_weight",
        lambda layer: torch.zeros(1),
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_prefill_warmup.warm_indexer", _fake_warm_indexer
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.KimiK3DeltaAttention", _FakeKdaAttn
    )
    cpu_dev = torch.device("cpu")
    monkeypatch.setattr("torch.accelerator.current_device_index", lambda: 0)
    monkeypatch.setattr("torch.accelerator.synchronize", lambda *a, **kw: None)
    monkeypatch.setattr("torch.device", lambda *a, **kw: cpu_dev)
    monkeypatch.setitem(sys.modules, "amd_kernels", fake_amd_kernels)
    monkeypatch.setitem(
        sys.modules, "amd_kernels.attention", fake_amd_kernels.attention
    )
    monkeypatch.setitem(
        sys.modules, "amd_kernels.attention.kda_common", fake_kda_common
    )

    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"l0": fake_layer})
    )
    assert not torch.is_inference_mode_enabled()
    akr_prefill_warmup.run(cfg)
    assert ("indexer", True) in states
    assert ("kda_prefill", True) in states
    assert ("watch", True) in states
    assert seen_proj_cols == [6336, 6336]


def test_sparse_mla_index_remap_rocm_registration_and_dcp_prefill_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.v1.attention.backends.mla import sparse_utils
    from vllm.v1.attention.backends.mla.sparse_utils import (
        _CONVERT_REQ_INDEX_TO_GLOBAL_INDEX_KERNEL,
    )

    if not hasattr(sparse_utils.triton, "next_power_of_2"):
        monkeypatch.setattr(
            sparse_utils.triton,
            "next_power_of_2",
            _next_power_of_2,
            raising=False,
        )

    dummy_mla = SimpleNamespace(
        attn_backend=SimpleNamespace(get_name=lambda: "ROCM_AITER_MLA_SPARSE"),
        kv_cache_dtype="fp8_ds_mla",
    )
    assert MLAAttention._uses_flat_kv_cache(dummy_mla) is True  # type: ignore[arg-type]

    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.sparse_utils.get_dcp_group",
        lambda: SimpleNamespace(rank_in_group=3),
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=8,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        model_config=SimpleNamespace(
            max_model_len=32768,
            hf_text_config=SimpleNamespace(index_topk=2048),
        ),
        attention_config=SimpleNamespace(
            hisparse_config=None,
            sparse_mla_shard_q=False,
        ),
    )
    keys = _CONVERT_REQ_INDEX_TO_GLOBAL_INDEX_KERNEL.get_warmup_keys(
        vllm_config,  # type: ignore[arg-type]
        block_stride_rows=64,
        block_size=64,
    )
    assert any(
        k.block_size == 64
        and k.block_stride_rows == 64
        and k.has_prefill_workspace is True
        and k.count_valid is True
        and k.compact_to_front is True
        and k.dcp_size == 8
        and k.dcp_rank == 3
        and k.num_topk_tokens == 2048
        for k in keys
    )


def test_triton_do_not_specialize_and_rocm_warmup_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.warmup import kimi_k3_triton_warmup as k3w
    from vllm.models.kimi_k3.amd.dsa import KimiK3DSAIndexer, KimiK3DSAIndexerKNorm
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import _norm_quantize_key
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as sparse_mod
    from vllm.v1.attention.ops import rocm_mla_bmm

    # Dynamic row counts must be marked do_not_specialize on all warmed kernels.
    assert 'do_not_specialize=["num_keys", "num_out"]' in inspect.getsource(
        getattr(_norm_quantize_key, "fn", _norm_quantize_key)
    )
    assert 'do_not_specialize=["rows"]' in inspect.getsource(
        getattr(sparse_mod._pack_valid_rows, "fn", sparse_mod._pack_valid_rows)
    )
    assert 'do_not_specialize=["M"]' in inspect.getsource(
        getattr(rocm_mla_bmm._wuv_bmm_kernel, "fn", rocm_mla_bmm._wuv_bmm_kernel)
    )
    assert 'do_not_specialize=["M"]' in inspect.getsource(
        getattr(
            rocm_mla_bmm._wuk_bmm_cat_pe_kernel,
            "fn",
            rocm_mla_bmm._wuk_bmm_cat_pe_kernel,
        )
    )

    # warm_pack_valid_rows covers ROWS=0, 16..512, and -1.
    compact_calls: list[tuple[int, bool]] = []

    def _fake_compact(
        indices: torch.Tensor, counts: torch.Tensor | None = None, **kw: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        compact_calls.append((int(indices.shape[0]), counts is not None))
        return kw["out_indptr"], kw["out_packed"]

    monkeypatch.setattr(sparse_mod, "_compact_dcp_indices", _fake_compact)
    sparse_mod.warm_pack_valid_rows(2048, torch.device("cpu"))
    assert compact_calls == [
        (1, False),
        (16, True),
        (32, True),
        (64, True),
        (128, True),
        (256, True),
        (512, True),
        (513, True),
    ]

    # warm_rocm_mla_wuv_bmm compiles all unique (bm, bv, bk, nw, has_gate) tiles.
    wuv_launches: list[tuple[int, int, int, int, bool]] = []

    class _FakeWuvKernel:
        def __getitem__(self, grid: Any):
            def _launch(*args: Any, **kw: Any) -> None:
                wuv_launches.append(
                    (
                        kw["BLOCK_M"],
                        kw["BLOCK_V"],
                        kw["BLOCK_K"],
                        kw["num_warps"],
                        kw["HAS_GATE"],
                    )
                )

            return _launch

    fake_w_uv = _as_fake_cuda(torch.zeros((12, 512, 128), dtype=torch.bfloat16))
    monkeypatch.setattr(rocm_mla_bmm.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(rocm_mla_bmm.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)
    monkeypatch.setattr(rocm_mla_bmm, "_wuv_bmm_kernel", _FakeWuvKernel())
    rocm_mla_bmm.warm_rocm_mla_wuv_bmm(
        fake_w_uv,
        dcp_world_size=8,
        has_gate=True,
    )
    assert len(wuv_launches) == len(set(wuv_launches))
    assert (16, 32, 128, 2, False) in wuv_launches
    assert (16, 64, 128, 4, False) in wuv_launches
    assert (64, 64, 64, 4, False) in wuv_launches
    assert (64, 128, 64, 8, False) in wuv_launches
    assert (64, 128, 64, 8, True) in wuv_launches

    # End-to-end kimi_k3_triton_warmup on ROCm triggers all 3 warmers.
    norm_calls: list[tuple[bool, int]] = []
    pack_calls: list[int] = []
    wuv_warm_calls: list[tuple[int, bool]] = []

    class _FakeIndexer(KimiK3DSAIndexer):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.use_fp4 = True
            self.fused_prep = True
            self.topk_tokens = 2048
            self.k_index_norm = KimiK3DSAIndexerKNorm(128, eps=1e-6)
            self.k_cache = SimpleNamespace(
                kv_cache=_as_fake_cuda(torch.zeros(2, 64, 68, dtype=torch.uint8))
            )

    class _FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.idx = _FakeIndexer()

    fake_model = _FakeModel()
    fake_mla_layer = SimpleNamespace(
        attn_backend=SimpleNamespace(get_name=lambda: "ROCM_AITER_MLA_SPARSE"),
        W_UV=fake_w_uv,
        W_UV_mxfp8=None,
    )
    fake_worker = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(index_topk=2048, mla_use_output_gate=True),
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=8)
        ),
        model_runner=SimpleNamespace(
            compilation_config=SimpleNamespace(
                static_forward_context={"mla0": fake_mla_layer}
            )
        ),
        get_model=lambda: fake_model,
    )

    def _record_store(
        keys,
        cache,
        slots,
        out,
        norm_weight=None,
        norm_bias=None,
        norm_eps=0.0,
    ) -> None:
        norm_calls.append((norm_weight is not None, int(slots[0].item())))

    with (
        patch.object(k3w.current_platform, "is_rocm", return_value=True),
        patch.object(k3w, "_get_kda_layer", return_value=None),
        patch(
            "vllm.models.kimi_k3.amd.ops.fp4_indexer.store_keys_and_reset",
            side_effect=_record_store,
        ),
        patch.object(
            sparse_mod,
            "warm_pack_valid_rows",
            side_effect=lambda topk, dev: pack_calls.append(topk),
        ),
        patch.object(
            rocm_mla_bmm,
            "warm_rocm_mla_wuv_bmm",
            side_effect=lambda w, *, dcp_world_size, has_gate: wuv_warm_calls.append(
                (dcp_world_size, has_gate)
            ),
        ),
    ):
        k3w.kimi_k3_triton_warmup(fake_worker)  # type: ignore[arg-type]

    # Both NORM=False and NORM=True warmed with slot=-1 (no live cache write).
    assert norm_calls == [(False, -1), (True, -1)]
    assert pack_calls == [2048]
    assert wuv_warm_calls == [(8, True)]
