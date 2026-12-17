# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for D27-B (engine/vllm#22): SM120 2-Wave/3-Wave Decode tail-wave
C_last Combine overlap via split shared_experts (w13 in W0 dispatch window,
w2 overlapped with C_last on comm stream).

Covers:
1. Env var registration (vllm/envs.py + vllm/envs_compile_factors.py, default OFF).
2. DeepseekV4MLP split numerical equivalence (0-ULP BF16/FP32, SiluAndMul &
   SiluAndMulWithClamp) and identical kernel dispatch (fused MXFP8 swizzled,
   low-M FP8 decode GEMV, padded-K gated MLP, TP>1 collective guard).
3. SharedExperts wrapper split contract & fallback guards.
4. 3-Wave & 2-Wave stream/event DAG ordering:
   - Phase 1 (w13) in W0 dispatch window before moe_entry & MoE(0)
   - Deferred Attn->FFN mHC anchored on moe_entry right after Phase 1
   - C(last) on comm stream waiting on ALL prior wave combines (_ev_wave_c[0..N-2])
   - Phase 2 (w2) launched after C(last) enqueue, after wait:m(N-1), and strictly
     before wait:c(N-1) -> true concurrency with C(last)
   - Final merge waiting for both C(last) and w2, numerically matching baseline
5. Chained mode (VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE=0), D0_BEFORE_SHARED (moe_stream w2),
   deferred QKV combine (VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE=1), and
   ACCUMULATE_SHARED=0 output handoff.
6. Complete safe fallback matrix (default OFF, C_LAST_STREAM != comm, disjoint
   comm GreenCtx, FULL_SMS > comm_green_sms, chunked allow_split=False, token
   count mismatch, Engram post-MoE overlap, unsupported shared_experts layer).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm import envs
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_rdma as rdma_mod,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

_REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(autouse=True)
def _vllm_config_ctx():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


class _CudaLikeTensor(torch.Tensor):
    """CPU tensor subclass reporting ``is_cuda=True`` for mock-stream tests."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_cuda_like(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_CudaLikeTensor)


class _MockLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        tp_size: int = 1,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn((out_features, in_features), dtype=dtype) * 0.05,
            requires_grad=False,
        )
        self.tp_size = tp_size
        self.reduce_results = reduce_results
        self.call_count = 0
        self.last_input: Any = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        self.call_count += 1
        self.last_input = x
        return x @ self.weight.t(), None


class _SplitTrackingMLP(nn.Module):
    """Deterministic BF16 SwiGLU MLP tracking exact call counts & stream events."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        timeline: list[tuple[str, str]],
        cur_stream: list[str],
        *,
        allow_split: bool = True,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(42)
        self.w13 = (
            torch.randn(
                (2 * intermediate_size, hidden_size), generator=gen, dtype=torch.float32
            )
            * 0.04
        ).to(torch.bfloat16)
        self.w2 = (
            torch.randn(
                (hidden_size, intermediate_size), generator=gen, dtype=torch.float32
            )
            * 0.04
        ).to(torch.bfloat16)
        self.act_fn = SiluAndMul()
        self.timeline = timeline
        self.cur_stream = cur_stream
        self._allow_split = allow_split
        self.full_calls = 0
        self.w13_calls = 0
        self.w2_calls = 0

    def supports_split_forward(self) -> bool:
        return self._allow_split

    def forward_gate_up_act(self, x: torch.Tensor) -> torch.Tensor:
        self.w13_calls += 1
        self.timeline.append((self.cur_stream[0], "shared_w13"))
        # Plain CPU tensor math (strip _CudaLikeTensor if present).
        x_cpu = x.as_subclass(torch.Tensor)
        gate_up = x_cpu @ self.w13.t()
        return self.act_fn(gate_up)

    def forward_down_proj(self, mid: torch.Tensor) -> torch.Tensor:
        self.w2_calls += 1
        self.timeline.append((self.cur_stream[0], "shared_w2"))
        return mid @ self.w2.t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.full_calls += 1
        self.timeline.append((self.cur_stream[0], "shared_full"))
        x_cpu = x.as_subclass(torch.Tensor)
        mid = self.act_fn(x_cpu @ self.w13.t())
        return mid @ self.w2.t()


class _UnsplittableMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        timeline: list[tuple[str, str]],
        cur_stream: list[str],
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.timeline = timeline
        self.cur_stream = cur_stream
        self.full_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.full_calls += 1
        self.timeline.append((self.cur_stream[0], "unsplittable_full"))
        return x.as_subclass(torch.Tensor) * 0.25


def _make_shared_experts_wrapper(
    layer: nn.Module,
    *,
    order: SharedExpertsOrder = SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
) -> SharedExperts:
    se = SharedExperts.__new__(SharedExperts)
    nn.Module.__init__(se)
    se.enable_dbo = False
    se._output = [None, None]
    se._layer = layer
    se._stream = None
    se._lora_fully_sharded = False
    se._mk_can_overlap_shared_experts = lambda: (
        order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
    )
    se._mk_prefers_multi_stream_shared_experts = lambda: (
        order == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
    )
    se._determine_shared_experts_order = lambda _inp: order  # type: ignore[method-assign]
    return se


def _build_mock_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_waves: int = 3,
    hidden_size: int = 4096,
    num_tokens: int = 8,
    comb_sms: int = 20,
    last_comb_sms: int = 32,
    comm_green_sms: int | None = 32,
    comb_green_sms: int | None = None,
    moe_green_sms: int | None = 156,
    comm_disjoint: bool = False,
    unchain_mode: str = "auto",
    d0_before_shared_mode: str = "off",
    accumulate_shared: bool = True,
    defer_last_combine: bool = False,
):
    timeline: list[tuple[str, str]] = []
    cur_stream = ["compute"]

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: Any) -> None:
            timeline.append((self.name, f"wait:{ev.name}"))

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: Any) -> None:
            timeline.append((stream.name, f"record:{self.name}"))

    @contextmanager
    def _fake_stream_ctx(stream: Any):
        prev = cur_stream[0]
        cur_stream[0] = stream.name
        try:
            yield
        finally:
            cur_stream[0] = prev

    # Deterministic per-wave routed outputs in BF16 so we can verify exact math!
    gen = torch.Generator().manual_seed(100 + num_waves)
    wave_routed = tuple(
        (
            torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.float32)
            * 0.1
        ).to(torch.bfloat16)
        for _ in range(num_waves)
    )

    class _FakeBuf:
        def __init__(self, slot: int, c_sms: int) -> None:
            self.slot = slot
            self.communication_dtype = "nvfp4"
            self.dispatch_dtype = "bf16"
            self.combine_reduction = "nvfp4_local_partial_planned"
            self.config = SimpleNamespace(dispatch_num_sms=12, combine_num_sms=c_sms)
            self.num_max_dispatch_tokens_per_rank = 64

        def dispatch(self, x, topk_ids, **kw):
            timeline.append((cur_stream[0], f"D{self.slot}"))
            return SimpleNamespace(
                data=torch.zeros((2, 4, hidden_size), dtype=torch.bfloat16),
                scales=None,
                counts=torch.zeros(2, dtype=torch.int32),
                handle=SimpleNamespace(slot=self.slot),
            )

        def combine(self, expert_out, handle, *, out, accumulate=False, **kw):
            timeline.append(
                (cur_stream[0], f"C{self.slot}:acc={int(bool(accumulate))}")
            )
            contrib = wave_routed[self.slot]
            if accumulate:
                acc = out.to(torch.float32) + contrib.to(torch.float32)
                out.copy_(acc.to(out.dtype))
            else:
                out.copy_(contrib)
            return SimpleNamespace(recv_hook=None)

    class _FakeExperts:
        a2_scale = None
        quant_config = None
        expects_unquantized_inputs = False
        quant_dtype = torch.bfloat16

        def finalize_weight_and_reduce_impl(self):
            return rdma_mod.TopKWeightAndReduceDelegate()

        def moe_problem_size(self, a1, w1, w2, topk_ids):
            return (1, a1.shape[0], hidden_size, hidden_size, topk_ids.shape[1])

        def workspace_shapes(self, *a, **kw):
            return ((4, 4), (4, 4), (2, 4, hidden_size))

        def workspace_dtype(self, dt):
            return torch.bfloat16

        def apply_expert_slice(self, **kw):
            timeline.append(
                (cur_stream[0], f"MoE:{kw['expert_start']}..{kw['expert_end']}")
            )

    compute_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    comb_s = _FakeStream("comb")
    moe_s = _FakeStream("moe")
    c_last_s = _FakeStream("c_last")

    real_add = rdma_mod._add_wave_combine_outputs

    def _traced_add(out: torch.Tensor, extras: tuple[torch.Tensor, ...]):
        timeline.append((cur_stream[0], f"add_merge:{len(extras)}"))
        return real_add(out, extras)

    monkeypatch.setattr(rdma_mod, "current_stream", lambda: compute_s)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(rdma_mod, "_add_wave_combine_outputs", _traced_add)
    monkeypatch.setattr(rdma_mod, "_unchain_combine_mode", lambda: unchain_mode)
    monkeypatch.setattr(
        rdma_mod, "_dispatch_before_shared_mode", lambda: d0_before_shared_mode
    )
    monkeypatch.setattr(rdma_mod.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        rdma_mod,
        "split_wave_counts_topk_ids",
        lambda topk_ids, _local_e, counts, _g2p: tuple(
            topk_ids.clone() for _ in range(len(counts))
        ),
    )

    bufs = tuple(
        _FakeBuf(w, last_comb_sms if w == num_waves - 1 else comb_sms)
        for w in range(num_waves)
    )
    pf = rdma_mod.FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=64,
        num_dispatchers=2,
        expert_pipeline=True,
        pipeline_comm_stream=disp_s,  # type: ignore[arg-type]
        pipeline_comm_stream_wave1=comb_s,  # type: ignore[arg-type]
        pipeline_combine_stream=comb_s,  # type: ignore[arg-type]
        pipeline_moe_stream=moe_s if moe_green_sms is not None else None,  # type: ignore[arg-type]
        pipeline_moe_green_sms=moe_green_sms,
        pipeline_comm_green_sms=comm_green_sms,
        pipeline_comb_green_sms=comb_green_sms,
        pipeline_last_combine_stream=c_last_s,  # type: ignore[arg-type]
        pipeline_wave_local_counts=(2,) * num_waves,
        pipeline_comm_disjoint=comm_disjoint,
        pipeline_disp_can_run_combine=True,
    )
    pf._expert_pipeline_accumulate_shared_output = accumulate_shared
    pf._expert_pipeline_defer_last_combine = defer_last_combine
    pf._ev_prep_done = _FakeEvent("prep")  # type: ignore[assignment]
    pf._ev_moe_entry = _FakeEvent("moe_entry")  # type: ignore[assignment]
    pf._ev_shared_w2_done = _FakeEvent("shared_w2_done")  # type: ignore[assignment]
    ev_wave_d: list[Any] = [_FakeEvent(f"d{i}") for i in range(num_waves)]
    ev_wave_moe: list[Any] = [_FakeEvent(f"m{i}") for i in range(num_waves)]
    ev_wave_c: list[Any] = [_FakeEvent(f"c{i}") for i in range(num_waves)]
    pf._ev_wave_d = ev_wave_d
    pf._ev_wave_moe = ev_wave_moe
    pf._ev_wave_c = ev_wave_c
    monkeypatch.setattr(pf, "_ensure_wave_events", lambda _n: None)
    monkeypatch.setattr(pf, "_get_wave_dispatch_out", lambda *a, **kw: None)
    monkeypatch.setattr(
        pf,
        "_allocate_n_wave_pipeline_buffers",
        lambda *a, **kw: (
            torch.zeros(1),
            torch.zeros(1),
            tuple(
                torch.zeros((2, 4, hidden_size), dtype=torch.bfloat16)
                for _ in range(3 if num_waves >= 3 else 2)
            ),
        ),
    )
    monkeypatch.setattr(
        pf,
        "_get_combine_stage_outs",
        lambda num_stages, num_tokens, hidden_size, dtype, device: tuple(
            torch.zeros((num_tokens, hidden_size), dtype=dtype)
            for _ in range(num_stages)
        ),
    )
    monkeypatch.setattr(pf, "_supports_expert_slice_num_sms", lambda _fe: False)
    monkeypatch.setattr(pf, "_postprocess_recv", lambda d, s, *a: (d, s))

    return SimpleNamespace(
        pf=pf,
        experts=_FakeExperts(),
        timeline=timeline,
        cur_stream=cur_stream,
        wave_routed=wave_routed,
        hidden_size=hidden_size,
        num_tokens=num_tokens,
        num_waves=num_waves,
    )


def test_env_registration_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs_src = (_REPO_ROOT / "vllm/envs.py").read_text(encoding="utf-8")
    assert '"VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS"' in envs_src
    assert "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS" in COMPILE_FACTORS

    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", raising=False)
    assert envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS is False

    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", truthy)
        assert envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS is True

    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", falsy)
        assert envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS is False


@pytest.mark.parametrize("use_clamp", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_deepseek_v4_mlp_split_numerical_equivalence_0ulp(
    use_clamp: bool,
    dtype: torch.dtype,
) -> None:
    from vllm.models.deepseek_v4.nvidia.model import DeepseekV4MLP

    torch.manual_seed(7)
    mlp = DeepseekV4MLP.__new__(DeepseekV4MLP)
    nn.Module.__init__(mlp)
    mlp.gate_up_proj = _MockLinear(64, 128, dtype=dtype)
    mlp.down_proj = _MockLinear(64, 64, dtype=dtype, tp_size=1, reduce_results=True)
    mlp.act_fn = SiluAndMulWithClamp(7.0) if use_clamp else SiluAndMul()
    mlp.gated_silu = None
    mlp._down_proj_padded_k = 0
    mlp._fused_gated_mlp = False
    mlp._can_fuse_down_proj_mxfp8 = False

    assert mlp.supports_split_forward() is True

    x = torch.randn((16, 64), dtype=dtype)
    y_full = mlp.forward(x)
    mid = mlp.forward_gate_up_act(x)
    y_split = mlp.forward_down_proj(mid)

    assert torch.equal(y_split, y_full), "Split MLP must be 0-ULP bit-identical"
    assert mlp.gate_up_proj.call_count == 2  # 1x full + 1x split
    assert mlp.down_proj.call_count == 2  # 1x full + 1x split

    # TP > 1 with reduce_results=True must disable split forward (collective safety).
    mlp.down_proj.tp_size = 2
    assert mlp.supports_split_forward() is False
    mlp.down_proj.reduce_results = False
    assert mlp.supports_split_forward() is True


def test_deepseek_v4_mlp_split_preserves_fused_mxfp8_and_decode_gemv_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.quantization.utils import (
        mxfp8_activation as mxfp8_act_mod,
    )
    from vllm.models.deepseek_v4.nvidia import model as dsv4_mod

    # 1. Verify fused MXFP8 path (b12x): gate_up_proj -> silu_and_mul_mxfp8_swizzled
    #    -> down_proj(QuantizedActivation) with strictly 1x calls.
    mlp = dsv4_mod.DeepseekV4MLP.__new__(dsv4_mod.DeepseekV4MLP)
    nn.Module.__init__(mlp)
    gate_up = _MockLinear(256, 512, dtype=torch.bfloat16)
    mlp.gate_up_proj = gate_up
    mlp.down_proj = _MockLinear(256, 256, dtype=torch.bfloat16)
    mlp.act_fn = SiluAndMulWithClamp(7.0)
    mlp.gated_silu = (7.0, 1.0, 0.0)
    mlp._down_proj_padded_k = 0
    mlp._fused_gated_mlp = False
    mlp._can_fuse_down_proj_mxfp8 = True

    def _cuda_gate_up(inp):
        gate_up.call_count += 1
        out = torch.ones((inp.shape[0], 512), dtype=torch.bfloat16)
        return _as_cuda_like(out), None

    gate_up.forward = _cuda_gate_up  # type: ignore[method-assign]

    fused_quant_calls: list[dict[str, Any]] = []
    sentinel_qa = QuantizedActivation(
        data=torch.zeros((48, 256), dtype=torch.uint8),
        scale=torch.zeros((1024,), dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((48, 256)),
        quant_key=kMxfp8Dynamic,
    )

    def _fake_silu_mxfp8(gate_up, **kw):
        fused_quant_calls.append(kw)
        return sentinel_qa

    monkeypatch.setattr(mxfp8_act_mod, "silu_and_mul_mxfp8_swizzled", _fake_silu_mxfp8)

    down_inputs: list[Any] = []

    def _capture_down(inp):
        down_inputs.append(inp)
        return torch.zeros((48, 256), dtype=torch.bfloat16), None

    mlp.down_proj.forward = _capture_down  # type: ignore[method-assign]

    x_hi = torch.zeros((48, 256), dtype=torch.bfloat16)
    mid_qa = mlp.forward_gate_up_act(x_hi)
    assert mid_qa is sentinel_qa
    assert len(fused_quant_calls) == 1
    assert fused_quant_calls[0]["clamped"] is True
    assert mlp.gate_up_proj.call_count == 1
    assert len(down_inputs) == 0  # w2 not run during Phase 1!

    out_hi = mlp.forward_down_proj(mid_qa)
    assert out_hi.shape == (48, 256)
    assert down_inputs == [sentinel_qa]

    # 2. Verify low-M decode GEMV path (num_rows <= SM12X_DECODE_GEMV.max_rows=24)
    #    both unpadded (gated_silu) and padded (_fused_gated_mlp).
    gemv_calls: list[dict[str, Any]] = []

    def _fake_apply_gated_silu(layer, x, limit, alpha=1.0, beta=0.0, *, padded_width=0):
        gemv_calls.append({"padded_width": padded_width, "rows": x.shape[0]})
        w = padded_width if padded_width > 0 else 256
        return torch.ones((x.shape[0], w), dtype=torch.bfloat16)

    monkeypatch.setattr(dsv4_mod, "apply_gated_silu", _fake_apply_gated_silu)

    x_lo = torch.zeros((16, 256), dtype=torch.bfloat16)
    mid_lo = mlp.forward_gate_up_act(x_lo)
    assert isinstance(mid_lo, torch.Tensor) and mid_lo.shape == (16, 256)
    assert gemv_calls[-1] == {"padded_width": 0, "rows": 16}

    mlp._fused_gated_mlp = True
    mlp._down_proj_padded_k = 384
    mid_pad = mlp.forward_gate_up_act(x_lo)
    assert isinstance(mid_pad, torch.Tensor) and mid_pad.shape == (16, 384)
    assert gemv_calls[-1] == {"padded_width": 384, "rows": 16}


def test_shared_experts_wrapper_split_contract_and_guards() -> None:
    timeline: list[tuple[str, str]] = []
    cur = ["compute"]
    splittable = _SplitTrackingMLP(16, 32, timeline, cur, allow_split=True)
    x = torch.randn((4, 16), dtype=torch.bfloat16)

    se_ok = _make_shared_experts_wrapper(
        splittable, order=SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
    )
    assert se_ok.supports_split_forward(x) is True

    # Non-MK_INTERNAL_OVERLAPPED order -> must decline split.
    se_no_ovl = _make_shared_experts_wrapper(
        splittable, order=SharedExpertsOrder.NO_OVERLAP
    )
    assert se_no_ovl.supports_split_forward(x) is False

    se_multi = _make_shared_experts_wrapper(
        splittable, order=SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
    )
    assert se_multi.supports_split_forward(x) is False

    # Layer reporting supports_split_forward() == False -> decline.
    disallowed = _SplitTrackingMLP(16, 32, timeline, cur, allow_split=False)
    se_dis = _make_shared_experts_wrapper(disallowed)
    assert se_dis.supports_split_forward(x) is False

    # Generic layer without split hooks -> decline.
    unsplittable = _UnsplittableMLP(16, timeline, cur)
    se_plain = _make_shared_experts_wrapper(unsplittable)
    assert se_plain.supports_split_forward(x) is False

    # Existing stored output -> decline to prevent double execution.
    se_ok._output[0] = torch.zeros((4, 16), dtype=torch.bfloat16)
    assert se_ok.supports_split_forward(x) is False
    se_ok._output[0] = None

    # Execute Phase 1 -> Phase 2 with store_output=False vs True.
    mid = se_ok.forward_gate_up_act(x, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
    assert mid is not None and se_ok.pop_ready_output() is None
    y1 = se_ok.forward_down_proj(mid, store_output=False)
    assert se_ok.pop_ready_output() is None
    y2 = se_ok.forward_down_proj(mid, store_output=True)
    assert se_ok.pop_ready_output() is y2
    assert torch.equal(y1, y2)


@pytest.mark.parametrize("unchain_mode", ["auto", "all"])
def test_3wave_split_shared_experts_timeline_and_numerical_equivalence(
    monkeypatch: pytest.MonkeyPatch,
    unchain_mode: str,
) -> None:
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        hidden_size=4096,
        num_tokens=8,
        comb_sms=20,
        last_comb_sms=32,
        comm_green_sms=32,
        moe_green_sms=156,
        comm_disjoint=False,
        unchain_mode=unchain_mode,
        d0_before_shared_mode="off",
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")

    torch.manual_seed(123)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.25).to(torch.bfloat16)
    topk_ids = torch.zeros((8, 2), dtype=torch.int32)
    topk_w = torch.ones((8, 2), dtype=torch.float32)

    # --- Baseline (VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS=0) ---
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "0")
    mlp_base = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se_base = _make_shared_experts_wrapper(mlp_base)
    out_base = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se_base,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )
    assert mlp_base.full_calls == 1
    assert mlp_base.w13_calls == 0 and mlp_base.w2_calls == 0
    assert se_base.pop_ready_output() is None

    # --- D27-B Split Shared Experts (VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS=1) ---
    env.timeline.clear()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    mlp_split = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se_split = _make_shared_experts_wrapper(mlp_split)

    mhc_anchor_events: list[Any] = []

    def _on_mhc(ev: Any) -> None:
        mhc_anchor_events.append(ev)
        env.timeline.append(("mhc_side", f"launch_after:{ev.name}"))

    rdma_mod.register_pending_mhc_coefficients(_on_mhc)

    out_split = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se_split,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )

    # 1. Strictly 1.0x weight reads: w13 once, w2 once, full never.
    assert mlp_split.full_calls == 0
    assert mlp_split.w13_calls == 1
    assert mlp_split.w2_calls == 1
    assert se_split.pop_ready_output() is None

    tl = env.timeline
    # 2. Phase 1 (w13) executes inside W0 dispatch window (after D0, before MoE0).
    d0_idx = tl.index(("disp", "D0"))
    w13_idx = tl.index(("compute", "shared_w13"))
    moe_entry_idx = tl.index(("compute", "record:moe_entry"))
    moe0_idx = tl.index(("moe", "MoE:0..2"))
    assert d0_idx < w13_idx < moe_entry_idx < moe0_idx

    # Deferred Attn->FFN mHC launches right after moe_entry (after w13).
    assert len(mhc_anchor_events) == 1
    mhc_idx = tl.index(("mhc_side", "launch_after:moe_entry"))
    assert moe_entry_idx < mhc_idx < moe0_idx

    # 3. C0 runs with accumulate=False (no race with deferred w2).
    assert ("comb", "C0:acc=0") in tl

    # 4. C2 (tail-wave c_last) runs on disp (comm stream) and waits on m2, c0, AND c1!
    c2_idx = tl.index(("disp", "C2:acc=0"))
    disp_wait_m2 = tl.index(("disp", "wait:m2"))
    disp_wait_c0 = tl.index(("disp", "wait:c0"))
    disp_wait_c1 = tl.index(("disp", "wait:c1"))
    assert disp_wait_m2 < c2_idx
    assert disp_wait_c0 < c2_idx
    assert disp_wait_c1 < c2_idx

    # 5. Phase 2 (w2) launches on compute AFTER C2 enqueue, AFTER compute wait:m2,
    #    and STRICTLY BEFORE compute waits on c2 -> concurrent with C2!
    comp_wait_m2 = tl.index(("compute", "wait:m2"))
    w2_idx = tl.index(("compute", "shared_w2"))
    comp_wait_c0 = tl.index(("compute", "wait:c0"))
    comp_wait_c1 = tl.index(("compute", "wait:c1"))
    comp_wait_c2 = tl.index(("compute", "wait:c2"))
    expected_extras = 2 if unchain_mode == "auto" else 3
    merge_idx = tl.index(("compute", f"add_merge:{expected_extras}"))

    assert c2_idx < comp_wait_m2 < w2_idx < comp_wait_c2 < merge_idx
    assert comp_wait_c0 < merge_idx
    assert comp_wait_c1 < merge_idx

    # 6. Exact numerical equivalence against FP32 reference and baseline.
    shared_ref = mlp_split.forward_down_proj(mlp_split.forward_gate_up_act(a1_cpu))
    ref_f32 = (
        env.wave_routed[0].to(torch.float32)
        + env.wave_routed[1].to(torch.float32)
        + env.wave_routed[2].to(torch.float32)
        + shared_ref.to(torch.float32)
    )
    torch.testing.assert_close(
        out_split.to(torch.float32), ref_f32, atol=2e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        out_split.to(torch.float32),
        out_base.to(torch.float32),
        atol=2e-2,
        rtol=1e-2,
    )


def test_3wave_split_shared_experts_chained_mode_unchain_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        unchain_mode="off",
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")

    torch.manual_seed(11)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    out = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )

    tl = env.timeline
    assert ("comb", "C0:acc=0") in tl
    assert ("comb", "C1:acc=1") in tl
    c2_idx = tl.index(("disp", "C2:acc=1"))
    assert tl.index(("disp", "wait:c0")) < c2_idx
    assert tl.index(("disp", "wait:c1")) < c2_idx
    w2_idx = tl.index(("compute", "shared_w2"))
    wait_c2_idx = tl.index(("compute", "wait:c2"))
    merge_idx = tl.index(("compute", "add_merge:1"))
    assert c2_idx < tl.index(("compute", "wait:m2")) < w2_idx < wait_c2_idx < merge_idx
    assert se.pop_ready_output() is None

    shared_ref = mlp.forward_down_proj(mlp.forward_gate_up_act(a1_cpu))
    ref = (
        env.wave_routed[0].float()
        + env.wave_routed[1].float()
        + env.wave_routed[2].float()
        + shared_ref.float()
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)


def test_2wave_split_shared_experts_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=2,
        unchain_mode="auto",
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")

    torch.manual_seed(17)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    out = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(4, 1, 1),
        w2=torch.zeros(4, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=8,
        local_num_experts=4,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )

    tl = env.timeline
    assert tl.index(("disp", "D0")) < tl.index(("compute", "shared_w13"))
    c1_idx = tl.index(("disp", "C1:acc=0"))
    assert tl.index(("disp", "wait:c0")) < c1_idx
    w2_idx = tl.index(("compute", "shared_w2"))
    wait_c1_idx = tl.index(("compute", "wait:c1"))
    merge_idx = tl.index(("compute", "add_merge:2"))
    assert c1_idx < tl.index(("compute", "wait:m1")) < w2_idx < wait_c1_idx < merge_idx

    shared_ref = mlp.forward_down_proj(mlp.forward_gate_up_act(a1_cpu))
    ref = env.wave_routed[0].float() + env.wave_routed[1].float() + shared_ref.float()
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)


def test_split_shared_experts_d0_before_shared_moe_stream_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        unchain_mode="auto",
        d0_before_shared_mode="always",
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")

    torch.manual_seed(23)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    out = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )

    tl = env.timeline
    w13_idx = tl.index(("moe", "shared_w13"))
    moe_entry_idx = tl.index(("moe", "record:moe_entry"))
    c2_idx = tl.index(("disp", "C2:acc=0"))
    w2_idx = tl.index(("moe", "shared_w2"))
    w2_rec_idx = tl.index(("moe", "record:shared_w2_done"))
    wait_c2_idx = tl.index(("compute", "wait:c2"))
    wait_w2_idx = tl.index(("compute", "wait:shared_w2_done"))
    merge_idx = tl.index(("compute", "add_merge:2"))

    assert w13_idx < moe_entry_idx < c2_idx < w2_idx < w2_rec_idx < wait_c2_idx
    assert wait_w2_idx < merge_idx

    shared_ref = mlp.forward_down_proj(mlp.forward_gate_up_act(a1_cpu))
    ref = (
        env.wave_routed[0].float()
        + env.wave_routed[1].float()
        + env.wave_routed[2].float()
        + shared_ref.float()
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)


def test_split_shared_experts_decode_defer_and_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        unchain_mode="auto",
        accumulate_shared=True,
        defer_last_combine=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")

    torch.manual_seed(31)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    try:
        out = env.pf.run_expert_pipeline(
            fused_experts=env.experts,  # type: ignore[arg-type]
            output=torch.zeros((8, 4096), dtype=torch.bfloat16),
            a1=_as_cuda_like(a1_cpu.clone()),
            w1=torch.zeros(6, 1, 1),
            w2=torch.zeros(6, 1, 1),
            topk_weights=torch.ones((8, 2), dtype=torch.float32),
            topk_ids=torch.zeros((8, 2), dtype=torch.int32),
            activation=rdma_mod.MoEActivation.SILU,
            global_num_experts=12,
            local_num_experts=6,
            expert_map=None,
            shared_experts=se,
            shared_experts_input=_as_cuda_like(a1_cpu.clone()),
        )
        assert rdma_mod.has_pending_chunk_combine()
        assert ("compute", "shared_w2") in env.timeline
        assert ("compute", "add_merge:2") not in env.timeline
        assert se.pop_ready_output() is None

        rdma_mod.flush_pending_chunk_combine()
        assert not rdma_mod.has_pending_chunk_combine()
        assert ("compute", "add_merge:2") in env.timeline

        shared_ref = mlp.forward_down_proj(mlp.forward_gate_up_act(a1_cpu))
        ref = (
            env.wave_routed[0].float()
            + env.wave_routed[1].float()
            + env.wave_routed[2].float()
            + shared_ref.float()
        )
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)
    finally:
        rdma_mod.flush_pending_chunk_combine()


def test_split_shared_experts_accumulate_disabled_hands_output_to_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        unchain_mode="auto",
        accumulate_shared=False,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")

    torch.manual_seed(37)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    routed_out = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )

    shared_out = se.pop_ready_output()
    assert shared_out is not None
    assert mlp.w13_calls == 1 and mlp.w2_calls == 1 and mlp.full_calls == 0
    assert env.timeline.index(("disp", "C2:acc=0")) < env.timeline.index(
        ("compute", "shared_w2")
    )
    assert env.timeline.index(("compute", "shared_w2")) < env.timeline.index(
        ("compute", "wait:c2")
    )

    shared_ref = mlp.forward_down_proj(mlp.forward_gate_up_act(a1_cpu))
    routed_ref = (
        env.wave_routed[0].float()
        + env.wave_routed[1].float()
        + env.wave_routed[2].float()
    )
    torch.testing.assert_close(
        shared_out.float(), shared_ref.float(), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(routed_out.float(), routed_ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "case",
    [
        "flag_off",
        "c_last_auto",
        "c_last_primary",
        "comm_disjoint",
        "full_sms_gt_comm_green",
        "chunked_allow_split_false",
        "se_token_mismatch",
        "engram_post_moe_ovl",
        "unsplittable_layer",
    ],
)
def test_split_shared_experts_safe_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        unchain_mode="auto",
        comm_disjoint=(case == "comm_disjoint"),
        last_comb_sms=(64 if case == "full_sms_gt_comm_green" else 32),
        comm_green_sms=32,
        accumulate_shared=True,
    )
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS",
        "0" if case == "flag_off" else "1",
    )
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_C_LAST_STREAM",
        "auto"
        if case == "c_last_auto"
        else ("primary" if case == "c_last_primary" else "comm"),
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")

    a1_cpu = torch.randn((8, 4096), dtype=torch.bfloat16)
    se_in_cpu = (
        torch.randn((16, 4096), dtype=torch.bfloat16)
        if case == "se_token_mismatch"
        else a1_cpu.clone()
    )

    if case == "unsplittable_layer":
        layer: nn.Module = _UnsplittableMLP(4096, env.timeline, env.cur_stream)
    else:
        layer = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(layer)

    if case == "engram_post_moe_ovl":
        rdma_mod.register_pending_post_moe1_overlap(
            lambda: env.timeline.append(("compute", "engram_wkv"))
        )

    try:
        env.pf.run_expert_pipeline(
            fused_experts=env.experts,  # type: ignore[arg-type]
            output=torch.zeros((8, 4096), dtype=torch.bfloat16),
            a1=_as_cuda_like(a1_cpu.clone()),
            w1=torch.zeros(6, 1, 1),
            w2=torch.zeros(6, 1, 1),
            topk_weights=torch.ones((8, 2), dtype=torch.float32),
            topk_ids=torch.zeros((8, 2), dtype=torch.int32),
            activation=rdma_mod.MoEActivation.SILU,
            global_num_experts=12,
            local_num_experts=6,
            expert_map=None,
            shared_experts=se,
            shared_experts_input=_as_cuda_like(se_in_cpu),
            allow_split_shared_experts=(case != "chunked_allow_split_false"),
        )
    finally:
        rdma_mod.pop_pending_post_moe1_overlap()

    if isinstance(layer, _SplitTrackingMLP):
        assert layer.full_calls == 1
        assert layer.w13_calls == 0 and layer.w2_calls == 0
    else:
        assert layer.full_calls == 1
    assert ("compute", "shared_w13") not in env.timeline
    assert ("compute", "shared_w2") not in env.timeline


def test_3wave_comm_c_last_waits_all_prior_waves_under_unchain_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even with D27-B OFF, 3-Wave VLLM_FLASHINFER_RDMA_C_LAST_STREAM=comm under
    unchain=all (C0 on comb, C1 on disp, C2 on disp) must wait on BOTH c0 and
    c1 before launching C2 on disp to prevent comm GreenCtx oversubscription."""
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        unchain_mode="all",
        comm_disjoint=False,
        last_comb_sms=32,
        comm_green_sms=32,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "0")

    env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(torch.zeros((8, 4096), dtype=torch.bfloat16)),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
    )

    tl = env.timeline
    assert ("comb", "C0:acc=0") in tl
    assert ("disp", "C1:acc=0") in tl
    c2_idx = tl.index(("disp", "C2:acc=0"))
    assert tl.index(("disp", "wait:c0")) < c2_idx
    assert tl.index(("disp", "wait:c1")) < c2_idx


def test_add_wave_combine_outputs_triple_extras_exact_fp32() -> None:
    torch.manual_seed(99)
    out = torch.randn((16, 128), dtype=torch.bfloat16)
    s1 = torch.randn((16, 128), dtype=torch.bfloat16)
    s2 = torch.randn((16, 128), dtype=torch.bfloat16)
    s3 = torch.randn((16, 128), dtype=torch.bfloat16)
    expected = (out.float() + s1.float() + s2.float() + s3.float()).to(torch.bfloat16)

    got = rdma_mod._add_wave_combine_outputs(out.clone(), (s1, s2, s3))
    assert torch.equal(got, expected)


def test_3wave_split_shared_experts_reuses_prequantized_mxfp8_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M > 32 raw-MXFP8 dispatch reuses x_mxfp8 QuantizedActivation for
    Phase 1 (w13) without duplicate quantization and still overlaps w2 with C2."""
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        hidden_size=4096,
        num_tokens=48,
        unchain_mode="auto",
        accumulate_shared=True,
    )
    for buf in env.pf.buffers:
        buf.dispatch_dtype = "raw"
        buf.dispatch_layout = SimpleNamespace(data_bytes=4096, scale_bytes=128)

    fake_q = torch.zeros((48, 4096), dtype=torch.float8_e4m3fn)
    fake_s = torch.zeros((48, 32), dtype=torch.int32)
    monkeypatch.setattr(rdma_mod, "_quantize_mxfp8_packed", lambda _x: (fake_q, fake_s))
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")

    seen_w13_inputs: list[Any] = []

    class _Mxfp8SplitMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = SimpleNamespace(prequantized_input=True)

        def supports_split_forward(self) -> bool:
            return True

        def forward_gate_up_act(self, x: Any) -> QuantizedActivation:
            seen_w13_inputs.append(x)
            env.timeline.append((env.cur_stream[0], "shared_w13_mxfp8"))
            return QuantizedActivation(
                data=torch.zeros((48, 256), dtype=torch.uint8),
                scale=torch.zeros((1024,), dtype=torch.uint8),
                orig_dtype=torch.bfloat16,
                orig_shape=torch.Size((48, 256)),
                quant_key=kMxfp8Dynamic,
            )

        def forward_down_proj(self, mid: QuantizedActivation) -> torch.Tensor:
            assert isinstance(mid, QuantizedActivation)
            env.timeline.append((env.cur_stream[0], "shared_w2_mxfp8"))
            return torch.full((48, 4096), 0.5, dtype=torch.bfloat16)

    mlp = _Mxfp8SplitMLP()
    se = _make_shared_experts_wrapper(mlp)
    a1_cuda = _as_cuda_like(torch.zeros((48, 4096), dtype=torch.bfloat16))

    out = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((48, 4096), dtype=torch.bfloat16),
        a1=a1_cuda,
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((48, 2), dtype=torch.float32),
        topk_ids=torch.zeros((48, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=a1_cuda,
    )

    assert len(seen_w13_inputs) == 1
    assert isinstance(seen_w13_inputs[0], QuantizedActivation)
    assert seen_w13_inputs[0].data is fake_q
    assert seen_w13_inputs[0].quant_key == kMxfp8Dynamic

    tl = env.timeline
    assert tl.index(("disp", "D0")) < tl.index(("compute", "shared_w13_mxfp8"))
    c2_idx = tl.index(("disp", "C2:acc=0"))
    w2_idx = tl.index(("compute", "shared_w2_mxfp8"))
    wait_c2_idx = tl.index(("compute", "wait:c2"))
    assert c2_idx < w2_idx < wait_c2_idx
    assert se.pop_ready_output() is None

    ref = (
        env.wave_routed[0].float()
        + env.wave_routed[1].float()
        + env.wave_routed[2].float()
        + 0.5
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("d0_mode", ["off", "always"])
def test_3wave_split_shared_experts_cudagraph_zero_dynamic_stream_event_alloc(
    monkeypatch: pytest.MonkeyPatch,
    d0_mode: str,
) -> None:
    """Under FULL_DECODE_ONLY CUDA Graph capture, split shared_experts must
    never dynamically instantiate torch.cuda.Event or torch.cuda.Stream."""
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        unchain_mode="auto",
        d0_before_shared_mode=d0_mode,
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: True)

    class _ForbiddenEvent:
        def __init__(self, *a, **kw) -> None:
            pytest.fail("Dynamic torch.cuda.Event during CG capture")

    class _ForbiddenStream:
        def __init__(self, *a, **kw) -> None:
            pytest.fail("Dynamic torch.cuda.Stream during CG capture")

    monkeypatch.setattr(torch.cuda, "Event", _ForbiddenEvent)
    monkeypatch.setattr(torch.cuda, "Stream", _ForbiddenStream)

    a1_cpu = torch.randn((8, 4096), dtype=torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )
    assert mlp.w13_calls == 1 and mlp.w2_calls == 1 and mlp.full_calls == 0


def test_split_shared_w2_on_moe_stream_env_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs_src = (_REPO_ROOT / "vllm/envs.py").read_text(encoding="utf-8")
    assert '"VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM"' in envs_src
    assert "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM" in COMPILE_FACTORS

    monkeypatch.delenv(
        "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM", raising=False
    )
    assert envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM is False
    for val in ("1", "true", "yes", "on"):
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM", val)
        assert envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM is True
    for val in ("0", "false", "no", "off"):
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM", val)
        assert envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM is False


@pytest.mark.parametrize(
    ("comm_disjoint", "comb_green_sms", "unchain_mode", "expected_c_last_stream"),
    [
        (False, None, "auto", "disp"),
        (False, None, "off", "disp"),
        (True, 32, "auto", "comb"),
        (True, 32, "off", "comb"),
    ],
)
@pytest.mark.parametrize("defer_last_combine", [False, True])
def test_split_shared_w2_on_moe_stream_and_disjoint_comm_c_last(
    monkeypatch: pytest.MonkeyPatch,
    comm_disjoint: bool,
    comb_green_sms: int | None,
    unchain_mode: str,
    expected_c_last_stream: str,
    defer_last_combine: bool,
) -> None:
    """When VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM=1 with
    split_shared_overlap (including disjoint comm GreenCtx C_last) and
    use_moe_green_stream=True:
    - Phase 1 (w13) stays on compute_stream (d0_before_shared=off).
    - _record_shared_experts_input_stream records shared_mid on moe_stream
      before launching Phase 2 (w2) on moe_stream FIFO after MoE(N-1).
    - Event sync guarantees compute_stream waits on BOTH C_last and
      shared_w2_done before merging (eager or deferred), and compute_stream
      waits on MoE(N-1) before returning under decode_defer."""
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        unchain_mode=unchain_mode,
        comm_disjoint=comm_disjoint,
        comb_green_sms=comb_green_sms,
        last_comb_sms=32,
        comm_green_sms=32,
        moe_green_sms=156,
        d0_before_shared_mode="off",
        accumulate_shared=True,
        defer_last_combine=defer_last_combine,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "comm")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM", "1")
    monkeypatch.setenv(
        "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "1" if defer_last_combine else "0"
    )

    recorded_streams: list[tuple[Any, str]] = []
    orig_record_se = rdma_mod._record_shared_experts_input_stream

    def _spy_record_se(record_fn: Any, se_in: Any, stream: Any) -> None:
        recorded_streams.append((se_in, getattr(stream, "name", str(stream))))
        orig_record_se(record_fn, se_in, stream)

    monkeypatch.setattr(rdma_mod, "_record_shared_experts_input_stream", _spy_record_se)

    torch.manual_seed(47)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    try:
        out = env.pf.run_expert_pipeline(
            fused_experts=env.experts,  # type: ignore[arg-type]
            output=torch.zeros((8, 4096), dtype=torch.bfloat16),
            a1=_as_cuda_like(a1_cpu.clone()),
            w1=torch.zeros(6, 1, 1),
            w2=torch.zeros(6, 1, 1),
            topk_weights=torch.ones((8, 2), dtype=torch.float32),
            topk_ids=torch.zeros((8, 2), dtype=torch.int32),
            activation=rdma_mod.MoEActivation.SILU,
            global_num_experts=12,
            local_num_experts=6,
            expert_map=None,
            shared_experts=se,
            shared_experts_input=_as_cuda_like(a1_cpu.clone()),
        )
        assert mlp.full_calls == 0 and mlp.w13_calls == 1 and mlp.w2_calls == 1
        assert se.pop_ready_output() is None

        # shared_mid recorded onto moe_stream before w2 launch.
        assert any(s == "moe" for _, s in recorded_streams)

        tl = env.timeline
        w13_idx = tl.index(("compute", "shared_w13"))
        moe2_idx = tl.index(("moe", "MoE:4..6"))
        w2_idx = tl.index(("moe", "shared_w2"))
        w2_rec_idx = tl.index(("moe", "record:shared_w2_done"))
        c2_acc = 0 if unchain_mode != "off" else 1
        c2_idx = tl.index((expected_c_last_stream, f"C2:acc={c2_acc}"))
        assert w13_idx < moe2_idx < w2_idx < w2_rec_idx
        assert c2_idx < w2_idx

        if defer_last_combine:
            assert rdma_mod.has_pending_chunk_combine()
            # compute_stream must still wait on MoE(N-1) before returning!
            assert ("compute", "wait:m2") in tl
            assert ("compute", "wait:shared_w2_done") not in tl
            rdma_mod.flush_pending_chunk_combine()
            assert not rdma_mod.has_pending_chunk_combine()

        wait_c2_idx = tl.index(("compute", "wait:c2"))
        wait_w2_idx = tl.index(("compute", "wait:shared_w2_done"))
        expected_extras = 1 if unchain_mode == "off" else (3 if comm_disjoint else 2)
        merge_idx = tl.index(("compute", f"add_merge:{expected_extras}"))
        assert w2_rec_idx < wait_w2_idx < merge_idx
        assert wait_c2_idx < merge_idx

        shared_ref = mlp.forward_down_proj(mlp.forward_gate_up_act(a1_cpu))
        ref = (
            env.wave_routed[0].float()
            + env.wave_routed[1].float()
            + env.wave_routed[2].float()
            + shared_ref.float()
        )
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)
    finally:
        rdma_mod.flush_pending_chunk_combine()
