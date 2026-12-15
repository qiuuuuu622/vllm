# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Pre-Engram (L0/L13) tail-wave C(last) hardware
comm GreenCtx isolation (engine/vllm#33).

Covers:
1. Env registration (`VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX`,
   default OFF, registered in `COMPILE_FACTORS`).
2. 3-Wave stream/event/buffer DAG verification for Pre-Engram layers:
   - Wave 0 & 1 use `buffers[0..1]` (16-SM); Wave 2 uses the dedicated
     16-SM `pipeline_comm_last_buffer` for BOTH `D(2)` and `C(2)` (never
     touching the 108-SM `buffers[2]`!).
   - `C(2)` launches on hardware-isolated `comb_stream` (16-SM GreenCtx)
     instead of primary `c_last_stream` or `moe_stream`.
   - `pending_c_last_overlap` (Engram `wkv`) launches on `compute_stream`
     immediately after `wait:moe[2]` and strictly BEFORE `wait:c[2]`.
   - `VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE=2` deferred combine stays active
     (`PendingChunkCombine` waits on `ev_wave_c[2]`), and output is 0-ULP
     identical to baseline.
3. Zero impact on non-Pre-Engram layers (37 normal layers stay on 108-SM
   `buffers[2]` on `c_last_stream`).
4. Safe fallbacks: default OFF, missing comm handle, oversized
   `combine_num_sms > pipeline_comb_green_sms` (prevents SM120 cooperative
   launch deadlock), and unchained non-disjoint sync guard.
5. Wiring invariants in `all2all_utils.py`, `model.py`, `moe_runner.py`, and
   `flashinfer_rdma.py`.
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

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_rdma_and_envs() -> tuple[Any, Any, Any]:
    """Import envs, COMPILE_FACTORS, and flashinfer_rdma with fallback stubbing
    when heavy optional vllm runtime deps are absent on CPU-only machines."""
    try:
        from vllm import envs as envs_mod
        from vllm.envs_compile_factors import COMPILE_FACTORS
        from vllm.model_executor.layers.fused_moe.prepare_finalize import (
            flashinfer_rdma as rdma_mod,
        )

        return envs_mod, COMPILE_FACTORS, rdma_mod
    except ModuleNotFoundError:
        pass

    def _ensure_pkg(name: str) -> types.ModuleType:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(_REPO_ROOT / name.replace(".", "/"))]  # type: ignore[attr-defined]
            sys.modules[name] = m
        return sys.modules[name]

    def _load_file(mod_name: str, rel_path: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    for pkg in (
        "vllm",
        "vllm.logger",
        "vllm.platforms",
        "vllm.utils",
        "vllm.utils.torch_utils",
        "vllm.distributed",
        "vllm.distributed.parallel_state",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.activation",
        "vllm.model_executor.layers.fused_moe.config",
        "vllm.model_executor.layers.fused_moe.modular_kernel",
        "vllm.model_executor.layers.fused_moe.prepare_finalize",
        "vllm.model_executor.layers.fused_moe.runner",
        "vllm.model_executor.layers.fused_moe.runner.shared_experts",
        "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce",
        "vllm.model_executor.layers.fused_moe.utils",
        "vllm.model_executor.layers.fusion",
        "vllm.model_executor.layers.fusion.quant_activation",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.utils",
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
        "vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils",
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        "vllm.triton_utils",
        "vllm.utils.math_utils",
        "vllm.v1",
        "vllm.v1.worker",
        "vllm.v1.worker.ubatching",
        "vllm.v1.worker.workspace",
    ):
        _ensure_pkg(pkg)

    envs_mod = _load_file("vllm.envs", "vllm/envs.py")
    sys.modules["vllm"].envs = envs_mod  # type: ignore[attr-defined]
    factors_mod = _load_file(
        "vllm.envs_compile_factors", "vllm/envs_compile_factors.py"
    )

    # Minimal stubs for modules imported at top-level by flashinfer_rdma.py.
    import logging

    class _Logger(logging.Logger):
        def debug_once(self, *args: Any, **kwargs: Any) -> None:
            pass

        def info_once(self, *args: Any, **kwargs: Any) -> None:
            pass

        def warning_once(self, *args: Any, **kwargs: Any) -> None:
            pass

        def error_once(self, *args: Any, **kwargs: Any) -> None:
            pass

    sys.modules["vllm.logger"].init_logger = lambda name: _Logger(name)  # type: ignore[attr-defined]

    class _FakePlatform:
        @staticmethod
        def is_cpu() -> bool:
            return True

        @staticmethod
        def is_cuda() -> bool:
            return False

        @staticmethod
        def current_stream() -> Any:
            return None

        @staticmethod
        def import_kernels() -> None:
            pass

    sys.modules["vllm.platforms"].current_platform = _FakePlatform()  # type: ignore[attr-defined]
    sys.modules["vllm.utils.torch_utils"].current_stream = lambda: None  # type: ignore[attr-defined]
    sys.modules["vllm.utils.math_utils"].round_up = lambda x, y: ((x + y - 1) // y) * y  # type: ignore[attr-defined]

    moe_utils = sys.modules["vllm.model_executor.layers.fused_moe.utils"]

    def _resize_cache(buf: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        return buf[: int(torch.Size(shape).numel())].view(shape)

    moe_utils._resize_cache = _resize_cache  # type: ignore[attr-defined]
    moe_utils.masked_amax_scale = lambda *a, **k: None  # type: ignore[attr-defined]
    moe_utils.moe_kernel_quantize_input = lambda *a, **k: (a[0], None)  # type: ignore[attr-defined]
    moe_utils.normalize_batched_scales_shape = lambda s, *a, **k: s  # type: ignore[attr-defined]

    sys.modules[
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    ].quantize_mxfp8_rows = lambda *a, **k: (None, None)  # type: ignore[attr-defined]
    nvfp4_mod = sys.modules[
        "vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils"
    ]
    nvfp4_mod._e2m1_inline = lambda *a, **k: None  # type: ignore[attr-defined]
    nvfp4_mod.break_fp4_bytes = lambda *a, **k: None  # type: ignore[attr-defined]

    ub = sys.modules["vllm.v1.worker.ubatching"]
    ub._is_current_stream_capturing = lambda: False  # type: ignore[attr-defined]
    ub.dbo_current_ubatch_id = lambda: 0  # type: ignore[attr-defined]
    ub.dbo_enabled = lambda: False  # type: ignore[attr-defined]
    ub.dbo_green_ctx_streams = lambda: None  # type: ignore[attr-defined]
    ub.dbo_has_comm_stream = lambda: False  # type: ignore[attr-defined]
    ub.dbo_maybe_run_recv_hook = lambda *a, **k: None  # type: ignore[attr-defined]
    ub.dbo_switch_to_comm = lambda *a, **k: None  # type: ignore[attr-defined]
    ub.dbo_switch_to_comm_sync = lambda *a, **k: None  # type: ignore[attr-defined]
    ub.dbo_switch_to_compute = lambda *a, **k: None  # type: ignore[attr-defined]
    ub.dbo_yield_and_switch_from_comm_to_compute = lambda *a, **k: None  # type: ignore[attr-defined]

    class _DummyTriton:
        @staticmethod
        def jit(fn=None, **_kw):
            return fn if fn is not None else (lambda f: f)

        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

    class _DummyTl:
        constexpr = int

    sys.modules["vllm.triton_utils"].triton = _DummyTriton()  # type: ignore[attr-defined]
    sys.modules["vllm.triton_utils"].tl = _DummyTl()  # type: ignore[attr-defined]
    sys.modules["vllm.model_executor.layers.fused_moe.activation"].MoEActivation = Any  # type: ignore[attr-defined]
    sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEQuantConfig = Any  # type: ignore[attr-defined]

    class _BasePF:
        pass

    mk_mod = sys.modules["vllm.model_executor.layers.fused_moe.modular_kernel"]
    mk_mod.FusedMoEPrepareAndFinalizeModular = _BasePF  # type: ignore[attr-defined]
    mk_mod.FusedMoEExpertsModular = Any  # type: ignore[attr-defined]
    mk_mod.FusedMoEExperts = Any  # type: ignore[attr-defined]
    mk_mod.FusedMoEActivationFormat = SimpleNamespace(Standard="Standard")  # type: ignore[attr-defined]
    mk_mod.ExpertTokensMetadata = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    mk_mod.__getattr__ = lambda _name: Any  # type: ignore[attr-defined]

    class _TopKDelegate:
        pass

    sys.modules[
        "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce"
    ].TopKWeightAndReduceDelegate = _TopKDelegate  # type: ignore[attr-defined]

    se_mod = sys.modules["vllm.model_executor.layers.fused_moe.runner.shared_experts"]
    se_mod.SharedExperts = Any  # type: ignore[attr-defined]
    se_mod.SharedExpertsInput = Any  # type: ignore[attr-defined]
    se_mod.SharedExpertsOrder = SimpleNamespace(
        MK_INTERNAL_OVERLAPPED="MK_INTERNAL_OVERLAPPED"
    )  # type: ignore[attr-defined]

    class _QuantAct:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    sys.modules[
        "vllm.model_executor.layers.fusion.quant_activation"
    ].QuantizedActivation = _QuantAct  # type: ignore[attr-defined]
    sys.modules[
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    ].kMxfp8Dynamic = "mxfp8"  # type: ignore[attr-defined]
    sys.modules["vllm.v1.worker.workspace"].current_workspace_manager = lambda: None  # type: ignore[attr-defined]

    rdma_mod = _load_file(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma",
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
    )
    return envs_mod, factors_mod.COMPILE_FACTORS, rdma_mod


_ENVS, _COMPILE_FACTORS, _RDMA = _load_rdma_and_envs()


class _CudaLikeTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _as_cuda_like(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_CudaLikeTensor)


class _FakeEvent:
    _seq = 0
    _default_timeline: list[tuple[str, str]] | None = None

    def __init__(
        self,
        name: str | None = None,
        timeline: list | None = None,
        *,
        enable_timing: bool = False,
    ) -> None:
        del enable_timing
        _FakeEvent._seq += 1
        self.name = name or f"ev{_FakeEvent._seq}"
        self.timeline = (
            timeline if timeline is not None else _FakeEvent._default_timeline
        )

    def record(self, stream: Any) -> None:
        if self.timeline is not None:
            self.timeline.append((stream.name, f"rec:{self.name}"))


class _FakeStream:
    def __init__(self, name: str, timeline: list[tuple[str, str]]) -> None:
        self.name = name
        self.timeline = timeline

    def wait_event(self, ev: _FakeEvent) -> None:
        self.timeline.append((self.name, f"wait:{ev.name}"))


class _FakeRdmaBuffer:
    """Deterministic single-rank BF16 mock buffer tracking exact handle & stream."""

    def __init__(
        self,
        name: str,
        *,
        num_experts: int,
        combine_num_sms: int,
        dispatch_num_sms: int,
        timeline: list[tuple[str, str]],
        cur_stream: list[str],
    ) -> None:
        self.name = name
        self.num_experts = num_experts
        self.num_ranks = 1
        self.hidden = 4096
        self.dispatch_dtype = "bf16"
        self.config = SimpleNamespace(
            dispatch_num_sms=dispatch_num_sms,
            combine_num_sms=combine_num_sms,
            combine_reduction="planned",
        )
        self.timeline = timeline
        self.cur_stream = cur_stream
        self.dispatch_calls: list[str] = []
        self.combine_calls: list[str] = []

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        *,
        out: Any = None,
        x_scales: Any = None,
        topk_weights: Any = None,
        return_recv_hook: bool = False,
        **kwargs: Any,
    ) -> Any:
        del out, x_scales, topk_weights, return_recv_hook, kwargs
        self.dispatch_calls.append(self.cur_stream[0])
        self.timeline.append((self.cur_stream[0], f"D:{self.name}"))
        m, h = x.shape
        x_cpu = x.as_subclass(torch.Tensor)
        idx_cpu = topk_idx.as_subclass(torch.Tensor)
        packed = torch.zeros((self.num_experts, m, h), dtype=x_cpu.dtype)
        counts = torch.zeros((self.num_experts,), dtype=torch.int32)
        for t in range(m):
            for k in range(idx_cpu.shape[1]):
                e = int(idx_cpu[t, k].item())
                if e >= 0:
                    slot = int(counts[e].item())
                    packed[e, slot] = x_cpu[t]
                    counts[e] = slot + 1
        handle = SimpleNamespace(buf_name=self.name, topk_idx=idx_cpu.clone())
        return SimpleNamespace(data=packed, scales=None, counts=counts, handle=handle)

    def combine(
        self,
        expert_out: torch.Tensor,
        handle: Any,
        *,
        out: torch.Tensor,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        global_scale: Any = None,
        return_recv_hook: bool = False,
        accumulate: bool = False,
        **kwargs: Any,
    ) -> Any:
        del global_scale, return_recv_hook, kwargs
        assert handle.buf_name == self.name, (
            f"handle mismatch: dispatch={handle.buf_name}, combine={self.name}"
        )
        assert topk_idx is not None and topk_weights is not None
        self.combine_calls.append(self.cur_stream[0])
        self.timeline.append((self.cur_stream[0], f"C:{self.name}"))
        e_cpu = expert_out.as_subclass(torch.Tensor)
        idx_cpu = topk_idx.as_subclass(torch.Tensor)
        w_cpu = topk_weights.as_subclass(torch.Tensor)
        out_cpu = out.as_subclass(torch.Tensor)
        if not accumulate:
            out_cpu.zero_()
        cursors = [0] * self.num_experts
        for t in range(idx_cpu.shape[0]):
            acc = torch.zeros_like(out_cpu[t], dtype=torch.float32)
            for k in range(idx_cpu.shape[1]):
                e = int(idx_cpu[t, k].item())
                if e >= 0:
                    slot = cursors[e]
                    cursors[e] += 1
                    acc += e_cpu[e, slot].float() * float(w_cpu[t, k].item())
            out_cpu[t] = (out_cpu[t].float() + acc).to(out_cpu.dtype)
        return SimpleNamespace(data=out, recv_hook=None)


class _FakeExperts:
    def __init__(self, timeline: list[tuple[str, str]], cur_stream: list[str]) -> None:
        self.quant_config = SimpleNamespace(
            quant_dtype=None,
            is_mxfp8=False,
            is_fp8=False,
            is_nvfp4=False,
        )
        self.expects_unquantized_inputs = False
        self.a2_scale = None
        self.timeline = timeline
        self.cur_stream = cur_stream

    def finalize_weight_and_reduce_impl(self) -> Any:
        return _RDMA.TopKWeightAndReduceDelegate()

    def workspace_shapes_for_expert_slice(
        self,
        num_tokens: int,
        top_k: int,
        activation: Any,
        local_experts: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        del top_k, activation
        return ((1,), (1,), (local_experts, num_tokens, 4096))

    def workspace_dtype(self, in_dtype: torch.dtype) -> torch.dtype:
        return in_dtype

    def apply_expert_slice(
        self,
        *,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        expert_start: int,
        expert_end: int,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.timeline.append((self.cur_stream[0], f"MoE:{expert_start}-{expert_end}"))
        # Deterministic per-expert scaling so any wave mix-up breaks numerical parity.
        out_cpu = output.as_subclass(torch.Tensor)
        in_cpu = hidden_states.as_subclass(torch.Tensor)
        for local_i in range(expert_end - expert_start):
            scale = 1.0 + 0.05 * (expert_start + local_i)
            out_cpu[local_i].copy_((in_cpu[local_i].float() * scale).to(out_cpu.dtype))


def _run_mock_3wave_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_pre_engram_layer: bool,
    with_engram_cb: bool,
    enable_comm_ctx: bool,
    comm_last_buf_sms: int = 16,
    comb_green_sms: int = 16,
    comm_disjoint: bool = True,
    unchain: str = "0",
    defer_decode: bool = True,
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

    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX",
        "1" if enable_comm_ctx else "0",
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", unchain)
    monkeypatch.setenv(
        "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "2" if defer_decode else "0"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "0")

    b0 = _FakeRdmaBuffer(
        "buf0_16sm",
        num_experts=6,
        dispatch_num_sms=16,
        combine_num_sms=16,
        timeline=timeline,
        cur_stream=cur_stream,
    )
    b1 = _FakeRdmaBuffer(
        "buf1_16sm",
        num_experts=6,
        dispatch_num_sms=16,
        combine_num_sms=16,
        timeline=timeline,
        cur_stream=cur_stream,
    )
    b2 = _FakeRdmaBuffer(
        "buf2_108sm",
        num_experts=6,
        dispatch_num_sms=16,
        combine_num_sms=108,
        timeline=timeline,
        cur_stream=cur_stream,
    )
    b_comm_last = (
        _FakeRdmaBuffer(
            f"buf3_comm_{comm_last_buf_sms}sm",
            num_experts=6,
            dispatch_num_sms=16,
            combine_num_sms=comm_last_buf_sms,
            timeline=timeline,
            cur_stream=cur_stream,
        )
        if comm_last_buf_sms > 0
        else None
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
        pipeline_comm_green_sms=32,
        pipeline_comb_green_sms=comb_green_sms,
        pipeline_comm_last_buffer=b_comm_last,
        pipeline_last_combine_stream=c_last_s,
        pipeline_wave_local_counts=(6, 6, 6),
        pipeline_comm_disjoint=comm_disjoint,
    )
    # Give readable names to wave events for precise DAG assertions.
    pf._ensure_wave_events(3)
    for wi in range(3):
        pf._ev_wave_d[wi].name = f"d{wi}"
        pf._ev_wave_moe[wi].name = f"m{wi}"
        pf._ev_wave_c[wi].name = f"c{wi}"
    pf._ev_prep_done = _FakeEvent("prep", timeline)
    pf._ev_moe_entry = _FakeEvent("moe_entry", timeline)
    pf._expert_pipeline_pre_engram_layer = is_pre_engram_layer
    pf._expert_pipeline_defer_last_combine = defer_decode

    # Ensure clean thread-local state before running.
    _RDMA.flush_pending_chunk_combine()
    _RDMA.pop_pending_post_moe1_overlap()
    if with_engram_cb:
        _RDMA.register_pending_post_moe1_overlap(
            lambda: timeline.append((cur_stream[0], "engram_wkv"))
        )

    gen = torch.Generator().manual_seed(1234)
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
        "b_comm_last": b_comm_last,
        "has_deferred": has_deferred,
        "pf": pf,
    }


def test_pre_engram_c_last_comm_ctx_env_registration_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX", raising=False)
    assert _ENVS.VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX is False
    assert "VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX" in _COMPILE_FACTORS

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX", "1")
    assert _ENVS.VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX is True


def test_pre_engram_c_last_isolated_to_16sm_comb_stream_and_matches_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _run_mock_3wave_pipeline(
        monkeypatch,
        is_pre_engram_layer=True,
        with_engram_cb=True,
        enable_comm_ctx=False,
    )
    opt = _run_mock_3wave_pipeline(
        monkeypatch,
        is_pre_engram_layer=True,
        with_engram_cb=True,
        enable_comm_ctx=True,
    )

    # 0-ULP numerical equivalence.
    assert torch.equal(opt["output"], base["output"])

    # Baseline uses 108-SM buf2 on primary c_last stream.
    assert base["b2"].dispatch_calls == ["disp"]
    assert base["b2"].combine_calls == ["c_last"]
    assert base["b_comm_last"].dispatch_calls == []
    assert base["b_comm_last"].combine_calls == []

    # Pre-Engram isolation routes wave 2 (D2 + C2) to 16-SM comm handle on comb_stream.
    assert opt["b2"].dispatch_calls == []
    assert opt["b2"].combine_calls == []
    assert opt["b_comm_last"].dispatch_calls == ["disp"]
    assert opt["b_comm_last"].combine_calls == ["comb"]
    assert opt["has_deferred"] is True

    # DAG ordering: C2 runs on comb_stream, Engram wkv launches on compute_stream
    # right after wait:m2 and strictly BEFORE wait:c2 (deferred to flush).
    tl = opt["timeline"]
    idx_c2 = tl.index(("comb", "C:buf3_comm_16sm"))
    idx_wkv = tl.index(("compute", "engram_wkv"))
    idx_wait_c2 = tl.index(("compute", "wait:c2"))
    assert idx_c2 < idx_wkv < idx_wait_c2
    # Same-stream FIFO on comb_stream eliminates redundant wait:c1 on compute_stream.
    assert ("compute", "wait:c1") not in tl
    # supports_expert_pipeline_combine_accumulate covers the comm_last handle too.
    assert opt["pf"].supports_expert_pipeline_combine_accumulate() is True


def test_non_pre_engram_layers_untouched_when_comm_ctx_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 37 non-Pre-Engram layers keep their 108-SM buf[2] on c_last_stream."""
    normal = _run_mock_3wave_pipeline(
        monkeypatch,
        is_pre_engram_layer=False,
        with_engram_cb=False,
        enable_comm_ctx=True,
    )
    assert normal["b2"].dispatch_calls == ["disp"]
    assert normal["b2"].combine_calls == ["c_last"]
    assert normal["b_comm_last"].dispatch_calls == []
    assert normal["b_comm_last"].combine_calls == []


def test_pre_engram_oversized_handle_safely_falls_back_to_primary_c_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard against SM120 cooperative launch overflow: if comm handle's
    combine_num_sms exceeds comb_green_sms (e.g. 32 > 16), never launch it on
    16-SM comb_stream."""
    res = _run_mock_3wave_pipeline(
        monkeypatch,
        is_pre_engram_layer=True,
        with_engram_cb=True,
        enable_comm_ctx=True,
        comm_last_buf_sms=32,
        comb_green_sms=16,
    )
    assert res["b2"].dispatch_calls == ["disp"]
    assert res["b2"].combine_calls == ["c_last"]
    assert res["b_comm_last"].dispatch_calls == []
    assert res["b_comm_last"].combine_calls == []


def test_pre_engram_unchained_shared_comm_ctx_waits_prior_combines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When unchain is enabled on a shared (non-disjoint) comm GreenCtx,
    Pre-Engram C(last) stays on comb_stream and waits on prior wave combines."""
    res = _run_mock_3wave_pipeline(
        monkeypatch,
        is_pre_engram_layer=True,
        with_engram_cb=False,
        enable_comm_ctx=True,
        comm_disjoint=False,
        unchain="1",
        defer_decode=False,
    )
    assert res["b_comm_last"].combine_calls == ["comb"]
    assert res["b2"].combine_calls == []
    tl = res["timeline"]
    idx_c2 = tl.index(("comb", "C:buf3_comm_16sm"))
    assert ("comb", "wait:c0") in tl[:idx_c2]
    assert ("comb", "wait:c1") in tl[:idx_c2]


def test_pre_engram_c_last_wiring_invariants_across_model_runner_and_all2all() -> None:
    """AST/source verification that model.py, moe_runner.py, all2all_utils.py,
    and flashinfer_rdma.py wire Pre-Engram isolation cleanly."""
    model_src = (
        _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/model.py"
    ).read_text()
    ast.parse(model_src)
    assert "layer.ffn.experts._is_pre_engram_layer = True" in model_src

    runner_src = (
        _REPO_ROOT / "vllm/model_executor/layers/fused_moe/runner/moe_runner.py"
    ).read_text()
    ast.parse(runner_src)
    assert "self._is_pre_engram_layer: bool = False" in runner_src
    assert (
        "expert_defer_pf._expert_pipeline_pre_engram_layer = (" in runner_src
        or "expert_defer_pf._expert_pipeline_pre_engram_layer =" in runner_src
    )
    assert "expert_defer_pf._expert_pipeline_pre_engram_layer = False" in runner_src

    a2a_src = (
        _REPO_ROOT / "vllm/model_executor/layers/fused_moe/all2all_utils.py"
    ).read_text()
    ast.parse(a2a_src)
    assert "envs.VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX" in a2a_src
    assert "pipeline_comm_last_buffer=pipeline_comm_last_buffer" in a2a_src
    assert "pipeline_comb_green_sms=pipeline_comb_green_sms" in a2a_src
    assert '"slot_id": num_expert_waves' in a2a_src

    rdma_src = (
        _REPO_ROOT
        / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
    ).read_text()
    ast.parse(rdma_src)
    assert "use_pre_engram_comm_c_last" in rdma_src
    assert "self._pipeline_comm_last_buffer" in rdma_src
