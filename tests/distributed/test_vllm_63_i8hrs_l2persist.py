# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for vLLM #63:
1. Track C `VLLM_RS_PCIE_DMA_CODEC=i8h_ring | i8h_a2a` routing, cache signature
   isolation, shard alignment, and graceful FlashInfer fallback.
2. `VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M` auto-gate single-wave ceiling.
3. SM120 L2 persisting cache access-policy window for DSpark `markov_w2`
   (`VLLM_DSPARK_MARKOV_L2_PERSIST=1`), including ABI layout, CUDA-Graph
   capture safety, hitRatio clamping, fail-safe error handling, and sampler
   loop bracketing.
"""

from __future__ import annotations

import ctypes
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators import pcie_dma_ring
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe
from vllm.models.deepseek_v41.nvidia.ops import fused_markov as nv_mk
from vllm.utils.math_utils import next_power_of_2
from vllm.v1.worker.gpu.spec_decode.dspark import fused_markov as v1_mk
from vllm.v1.worker.gpu.spec_decode.dspark import l2_persist

pytestmark = pytest.mark.cpu_test


# ---------------------------------------------------------------------------
# 1. VLLM_RS_PCIE_DMA_CODEC = i8h_ring | i8h_a2a
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("i8h_ring", "i8h_ring"),
        ("I8H_RING", "I8H_RING"),
        ("i8h_a2a", "i8h_a2a"),
        ("I8H_A2A", "I8H_A2A"),
    ],
)
def test_rs_pcie_dma_codec_env_accepts_i8h(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: str
) -> None:
    monkeypatch.setenv("VLLM_RS_PCIE_DMA_CODEC", raw)
    actual = envs.VLLM_RS_PCIE_DMA_CODEC
    assert actual == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("bf16", ""),
        ("BF16", ""),
        ("i8_ring", "i8_ring"),
        ("i8_a2a", "i8_a2a"),
        ("i8h_ring", "i8h_ring"),
        ("I8H_RING", "i8h_ring"),
        ("i8h_a2a", "i8h_a2a"),
        ("I8H_A2A", "i8h_a2a"),
    ],
)
def test_normalize_rs_codec_valid(raw: str, expected: str) -> None:
    assert pcie_dma_ring._normalize_rs_codec(raw) == expected


def test_normalize_rs_codec_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unsupported PCIe DMA reduce-scatter codec"):
        pcie_dma_ring._normalize_rs_codec("mx_ring")


def _build_ring_with_fake_b12x(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rs_codec: str,
    rejected_rs_codecs: set[str] | None = None,
    always_raise_msg: str | None = None,
) -> tuple[
    pcie_dma_ring.PcieDmaRing,
    list[dict[str, Any]],
    list[tuple[int, ...]],
]:
    dma_calls: list[dict[str, Any]] = []
    sharded_calls: list[tuple[int, ...]] = []
    rejected = rejected_rs_codecs or set()

    class FakeRuntime:
        def __init__(self, **kwargs: Any) -> None:
            dma_calls.append(dict(kwargs))
            if always_raise_msg is not None:
                raise ValueError(always_raise_msg)
            req_rs = kwargs.get("rs_fp8", "")
            if req_rs in rejected:
                raise ValueError(
                    f"unrecognized PCIe DMA reduce-scatter wire mode: {req_rs!r}"
                )
            self.min_bytes = 0

        def prepare_eager_replay(self, dtype, *, plan, extra_elements=()) -> None:
            pass

        def prepare_sharded_replay(self, dtype, *, plan, shard_elements=()) -> None:
            sharded_calls.append(tuple(shard_elements))

    class FakeSession:
        def __init__(self, *, device, autotune) -> None:
            pass

        def prepare(self, reqs):
            return Mock()

        def capture(self):
            return nullcontext()

    fake_pcie = types.ModuleType("b12x.comm.pcie")
    fake_pcie.is_supported = lambda dev: True  # type: ignore[attr-defined]
    fake_pcie.DmaAllReduce = FakeRuntime  # type: ignore[attr-defined]
    fake_pcie.query_from_runtime = lambda rt, surface, call: object()  # type: ignore[attr-defined]
    fake_pcie.plan = lambda q, runtime: SimpleNamespace(  # type: ignore[attr-defined]
        request=lambda name, prepare_call: object()
    )

    fake_comm = types.ModuleType("b12x.comm")
    fake_comm.pcie = fake_pcie  # type: ignore[attr-defined]

    fake_pcie_dma = types.ModuleType("b12x.comm.pcie.pcie_dma")
    fake_pcie_dma.FP8_QUANT_BLOCK = 128  # type: ignore[attr-defined]
    fake_pcie_dma.SUPPORTED_WORLD_SIZES = (2, 4, 6, 8, 10)  # type: ignore[attr-defined]

    fake_prep = types.ModuleType("b12x.comm.pcie._dma_preparation")
    fake_prep.prepared_call = lambda state, inp, out: object()  # type: ignore[attr-defined]

    fake_preparation = types.ModuleType("b12x.preparation")
    fake_preparation.PreparationSession = FakeSession  # type: ignore[attr-defined]

    fake_b12x = types.ModuleType("b12x")
    fake_b12x.comm = fake_comm  # type: ignore[attr-defined]
    fake_b12x.preparation = fake_preparation  # type: ignore[attr-defined]

    for name, mod in (
        ("b12x", fake_b12x),
        ("b12x.comm", fake_comm),
        ("b12x.comm.pcie", fake_pcie),
        ("b12x.comm.pcie.pcie_dma", fake_pcie_dma),
        ("b12x.comm.pcie._dma_preparation", fake_prep),
        ("b12x.preparation", fake_preparation),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(dist, "get_world_size", lambda group: 8)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: SimpleNamespace())

    ring = pcie_dma_ring.PcieDmaRing(
        group=Mock(),
        device=torch.device("cpu"),
        all_reduce_min_bytes=0,
        sharded_min_bytes=1 << 20,
        max_bytes=64 << 20,
        shard_numels=(131072, 131080),
        rs_codec=rs_codec,
    )
    return ring, dma_calls, sharded_calls


@pytest.mark.parametrize("rs_codec", ["i8h_ring", "i8h_a2a"])
def test_pcie_dma_ring_forwards_i8h_rs_codec(
    monkeypatch: pytest.MonkeyPatch, rs_codec: str
) -> None:
    ring, dma_calls, sharded_calls = _build_ring_with_fake_b12x(
        monkeypatch, rs_codec=rs_codec
    )
    assert not ring.disabled
    assert ring.rs_codec == rs_codec
    assert len(dma_calls) == 1
    assert dma_calls[0]["rs_fp8"] == rs_codec
    # Compressed RS requires FP8_QUANT_BLOCK (128) shard alignment.
    assert sharded_calls == [(131072,)]
    assert f":{rs_codec}:" in ring.dispatch_signature()


def test_pcie_dma_ring_dispatch_signatures_distinct_for_rs_codecs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sigs = {}
    for codec in ("", "i8_ring", "i8_a2a", "i8h_ring", "i8h_a2a"):
        ring, _, _ = _build_ring_with_fake_b12x(monkeypatch, rs_codec=codec)
        sigs[codec] = ring.dispatch_signature()
    assert len(set(sigs.values())) == len(sigs)


@pytest.mark.parametrize(
    ("requested", "rejected", "expected_codec", "expected_shards"),
    [
        ("i8h_ring", {"i8h_ring"}, "i8_ring", (131072,)),
        ("i8h_a2a", {"i8h_a2a"}, "i8_a2a", (131072,)),
        ("i8h_ring", {"i8h_ring", "i8_ring"}, "", (131072, 131080)),
        ("i8h_a2a", {"i8h_a2a", "i8_a2a"}, "", (131072, 131080)),
    ],
)
def test_pcie_dma_ring_i8h_rs_graceful_fallback(
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    rejected: set[str],
    expected_codec: str,
    expected_shards: tuple[int, ...],
) -> None:
    ring, dma_calls, sharded_calls = _build_ring_with_fake_b12x(
        monkeypatch, rs_codec=requested, rejected_rs_codecs=rejected
    )
    assert not ring.disabled
    assert ring.rs_codec == expected_codec
    assert sharded_calls == [expected_shards]
    assert f":{expected_codec}:" in ring.dispatch_signature()
    assert len(dma_calls) == len(rejected) + 1
    if expected_codec:
        assert dma_calls[-1]["rs_fp8"] == expected_codec
    else:
        assert "rs_fp8" not in dma_calls[-1]


def test_pcie_dma_ring_does_not_swallow_unrelated_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="unrelated fp8 error"):
        _build_ring_with_fake_b12x(
            monkeypatch,
            rs_codec="i8h_ring",
            always_raise_msg="unrelated fp8 error",
        )


def test_pcie_dma_ring_explicit_i8_ring_rejection_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="unrecognized"):
        _build_ring_with_fake_b12x(
            monkeypatch,
            rs_codec="i8_ring",
            rejected_rs_codecs={"i8_ring"},
        )


# ---------------------------------------------------------------------------
# 2. VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M
# ---------------------------------------------------------------------------


def test_w13_fused_silu_mxfp8_max_m_env_and_auto_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M" in COMPILE_FACTORS
    monkeypatch.delenv("VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M", raising=False)
    assert envs.VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M == 288
    assert fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=8, valid_shape_m=288
    )
    assert not fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=8, valid_shape_m=289
    )

    # Lowering to 192 routes mid-M EP decode (193..4095) back to Stream-K.
    monkeypatch.setenv("VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M", "192")
    assert envs.VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M == 192
    assert fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=8, valid_shape_m=192
    )
    assert not fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=8, valid_shape_m=193
    )
    assert not fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=8, valid_shape_m=288
    )
    # Prefill (>=4096), TP-only (ep_size==1), and force (auto_gate=False) stay True.
    assert fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=8, valid_shape_m=4096
    )
    assert fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=1, valid_shape_m=256
    )
    assert fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=8, valid_shape_m=256, auto_gate=False
    )
    # Explicit kwarg overrides env.
    assert fused_humming_moe.should_use_w13_fused_silu_mxfp8(
        ep_size=8, valid_shape_m=256, single_wave_max_m=256
    )


def test_humming_experts_base_uses_cached_w13_max_m() -> None:
    obj = object.__new__(fused_humming_moe.HummingGroupedExperts)
    obj._w13_fused_silu_mxfp8 = True
    obj._w13_fused_can_bypass = True
    obj._w13_fused_auto_gate = True
    obj._w13_fused_single_wave_max_m = 192
    obj._ep_size = 8

    assert obj._should_use_w13_fused_silu_mxfp8(192) is True
    assert obj._should_use_w13_fused_silu_mxfp8(193) is False
    assert obj._should_use_w13_fused_silu_mxfp8(4096) is True


# ---------------------------------------------------------------------------
# 3. VLLM_DSPARK_MARKOV_L2_PERSIST (SM120 L2 Persisting Window)
# ---------------------------------------------------------------------------


class _FakeCudaTensor(torch.Tensor):
    """CPU tensor reporting `is_cuda=True` for unit-testing CUDA API paths."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _make_fake_cuda_weight(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype).as_subclass(_FakeCudaTensor)


class _FakeCudaL2Runtime:
    """In-memory mock of `_CudaL2Runtime` recording all CUDA Runtime calls."""

    def __init__(
        self,
        *,
        max_persisting: int = 64 << 20,
        max_window: int = 64 << 20,
        initial_limit: int = 0,
        attr_status: int = 0,
        set_limit_status: int = 0,
        stream_attr_statuses: list[int] | None = None,
    ) -> None:
        self.max_persisting = max_persisting
        self.max_window = max_window
        self.current_limit = initial_limit
        self.attr_status = attr_status
        self.set_limit_status = set_limit_status
        self.stream_attr_statuses = list(stream_attr_statuses or [])

        self.set_limit_calls: list[tuple[int, int]] = []
        self.stream_attr_calls: list[dict[str, Any]] = []
        self.clear_error_calls: int = 0

    def cudaDeviceGetAttribute(self, out_ptr: Any, attr: int, dev: int) -> int:
        if self.attr_status != 0:
            return self.attr_status
        target = out_ptr._obj
        if attr == l2_persist._CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE:
            target.value = self.max_persisting
        elif attr == l2_persist._CUDA_DEV_ATTR_MAX_ACCESS_POLICY_WINDOW_SIZE:
            target.value = self.max_window
        else:
            return 1
        return 0

    def cudaDeviceGetLimit(self, out_ptr: Any, limit: int) -> int:
        assert limit == l2_persist._CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE
        out_ptr._obj.value = self.current_limit
        return 0

    def cudaDeviceSetLimit(self, limit: int, value: Any) -> int:
        val_int = int(value.value if hasattr(value, "value") else value)
        self.set_limit_calls.append((limit, val_int))
        if self.set_limit_status != 0:
            return self.set_limit_status
        self.current_limit = val_int
        return 0

    def cudaStreamSetAttribute(
        self, stream: Any, attr: int, attr_val_ptr: Any
    ) -> int:
        val = attr_val_ptr._obj.accessPolicyWindow
        self.stream_attr_calls.append(
            {
                "stream": int(stream.value or 0),
                "attr": attr,
                "base_ptr": int(val.base_ptr or 0),
                "num_bytes": int(val.num_bytes),
                "hitRatio": float(val.hitRatio),
                "hitProp": int(val.hitProp),
                "missProp": int(val.missProp),
            }
        )
        if self.stream_attr_statuses:
            return self.stream_attr_statuses.pop(0)
        return 0

    def clear_error(self) -> None:
        self.clear_error_calls += 1


def _install_fake_l2_runtime(
    monkeypatch: pytest.MonkeyPatch,
    rt: _FakeCudaL2Runtime | None,
    *,
    capturing: bool = False,
    stream_ptr: int = 0xCAFE0000,
    dev_idx: int = 0,
) -> None:
    l2_persist._reset_state_for_tests()
    monkeypatch.setattr(l2_persist, "_load_cuda_l2_runtime", lambda: rt)
    monkeypatch.setattr(l2_persist, "_is_stream_capturing", lambda dev: capturing)
    monkeypatch.setattr(l2_persist, "_current_stream_ptr", lambda dev: stream_ptr)
    monkeypatch.setattr(l2_persist, "_device_index", lambda w: dev_idx)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_l2_persist_abi_layout_and_env_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_DSPARK_MARKOV_L2_PERSIST" in COMPILE_FACTORS
    monkeypatch.delenv("VLLM_DSPARK_MARKOV_L2_PERSIST", raising=False)
    assert envs.VLLM_DSPARK_MARKOV_L2_PERSIST is False

    # Verify LP64 C ABI offsets of struct cudaAccessPolicyWindow & 64-byte union.
    win = l2_persist.CudaAccessPolicyWindow
    assert win.base_ptr.offset == 0
    assert win.num_bytes.offset == 8
    assert win.hitRatio.offset == 16
    assert win.hitProp.offset == 20
    assert win.missProp.offset == 24
    assert ctypes.sizeof(l2_persist.CudaStreamAttrValue) == 64


def test_l2_persist_disabled_is_pure_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "0")
    probed = []
    l2_persist._reset_state_for_tests()
    monkeypatch.setattr(
        l2_persist,
        "_load_cuda_l2_runtime",
        lambda: probed.append(True) or None,
    )
    w2 = _make_fake_cuda_weight((1024, 256), torch.float8_e4m3fn)
    assert l2_persist.prepare_markov_l2_persist(w2) is False
    with l2_persist.markov_l2_persist_window(w2):
        pass
    assert probed == []


def test_l2_persist_prepare_and_window_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "1")
    rt = _FakeCudaL2Runtime(
        max_persisting=64 << 20, max_window=64 << 20, initial_limit=0
    )
    _install_fake_l2_runtime(monkeypatch, rt, capturing=False, stream_ptr=0xBEEF1000)

    # 32 MiB FP8-like tensor fits 100% inside 64 MiB persisting budget.
    w2 = _make_fake_cuda_weight((129280, 256), torch.float8_e4m3fn)
    assert l2_persist.prepare_markov_l2_persist(w2) is True
    assert rt.set_limit_calls == [
        (l2_persist._CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE, w2.nbytes)
    ]

    # Second prepare on same/smaller weight does NOT re-call cudaDeviceSetLimit.
    assert l2_persist.prepare_markov_l2_persist(w2) is True
    assert len(rt.set_limit_calls) == 1

    # Window enter sets persisting policy, exit resets num_bytes=0.
    with l2_persist.markov_l2_persist_window(w2):
        assert len(rt.stream_attr_calls) == 1
        enable = rt.stream_attr_calls[0]
        assert enable["stream"] == 0xBEEF1000
        assert enable["attr"] == l2_persist._CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW
        assert enable["base_ptr"] == w2.data_ptr()
        assert enable["num_bytes"] == w2.nbytes
        assert enable["hitRatio"] == pytest.approx(1.0)
        assert enable["hitProp"] == l2_persist._CUDA_ACCESS_PROPERTY_PERSISTING
        assert enable["missProp"] == l2_persist._CUDA_ACCESS_PROPERTY_STREAMING

    assert len(rt.stream_attr_calls) == 2
    reset = rt.stream_attr_calls[1]
    assert reset["stream"] == 0xBEEF1000
    assert reset["num_bytes"] == 0
    assert reset["base_ptr"] == 0
    assert reset["hitProp"] == l2_persist._CUDA_ACCESS_PROPERTY_NORMAL


def test_l2_persist_never_shrinks_existing_limit_and_clamps_hit_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "1")
    # Existing limit 48 MiB, max_persisting 48 MiB, max_window 60 MiB.
    rt = _FakeCudaL2Runtime(
        max_persisting=48 << 20,
        max_window=60 << 20,
        initial_limit=48 << 20,
    )
    _install_fake_l2_runtime(monkeypatch, rt, capturing=False)

    # 63.1 MiB BF16 markov_w2 > 60 MiB window cap > 48 MiB persisting cap.
    w2_bf16 = _make_fake_cuda_weight((129280, 256), torch.bfloat16)
    assert l2_persist.prepare_markov_l2_persist(w2_bf16) is True
    # Already at 48 MiB -> must NOT call cudaDeviceSetLimit.
    assert rt.set_limit_calls == []

    with l2_persist.markov_l2_persist_window(w2_bf16):
        pass

    assert len(rt.stream_attr_calls) == 2
    enable = rt.stream_attr_calls[0]
    assert enable["num_bytes"] == 60 << 20
    assert enable["hitRatio"] == pytest.approx(48.0 / 60.0)
    assert rt.stream_attr_calls[1]["num_bytes"] == 0


def test_l2_persist_cuda_graph_capture_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "1")
    rt = _FakeCudaL2Runtime(max_persisting=64 << 20, max_window=64 << 20)
    w2 = _make_fake_cuda_weight((16384, 256), torch.float8_e4m3fn)

    # 1. If not prepared yet and capture IS active, MUST NOT call cudaDeviceSetLimit.
    _install_fake_l2_runtime(monkeypatch, rt, capturing=True, stream_ptr=0xC0DE0001)
    assert l2_persist.prepare_markov_l2_persist(w2) is False
    assert rt.set_limit_calls == []
    with l2_persist.markov_l2_persist_window(w2):
        pass
    assert rt.set_limit_calls == []
    assert rt.stream_attr_calls == []

    # 2. Prepare outside capture, then enter window DURING capture:
    #    cudaStreamSetAttribute IS recorded into the graph without SetLimit.
    monkeypatch.setattr(l2_persist, "_is_stream_capturing", lambda dev: False)
    assert l2_persist.prepare_markov_l2_persist(w2) is True
    assert len(rt.set_limit_calls) == 1

    monkeypatch.setattr(l2_persist, "_is_stream_capturing", lambda dev: True)
    with l2_persist.markov_l2_persist_window(w2):
        pass
    assert len(rt.set_limit_calls) == 1  # No SetLimit during capture!
    assert len(rt.stream_attr_calls) == 2
    assert rt.stream_attr_calls[0]["num_bytes"] == w2.nbytes
    assert rt.stream_attr_calls[1]["num_bytes"] == 0


def test_l2_persist_resets_window_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "1")
    rt = _FakeCudaL2Runtime()
    _install_fake_l2_runtime(monkeypatch, rt, capturing=False)
    w2 = _make_fake_cuda_weight((4096, 256), torch.float8_e4m3fn)

    with (
        pytest.raises(RuntimeError, match="boom"),
        l2_persist.markov_l2_persist_window(w2),
    ):
        raise RuntimeError("boom")

    assert len(rt.stream_attr_calls) == 2
    assert rt.stream_attr_calls[1]["num_bytes"] == 0


def test_l2_persist_fails_safe_on_cuda_errors_and_missing_lib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "1")
    w2 = _make_fake_cuda_weight((4096, 256), torch.float8_e4m3fn)

    # Missing libcudart -> silent no-op.
    _install_fake_l2_runtime(monkeypatch, None, capturing=False)
    assert l2_persist.prepare_markov_l2_persist(w2) is False
    with l2_persist.markov_l2_persist_window(w2):
        pass

    # cudaDeviceSetLimit error -> clears error, disables device, never raises.
    rt_limit_err = _FakeCudaL2Runtime(set_limit_status=999)
    _install_fake_l2_runtime(monkeypatch, rt_limit_err, capturing=False)
    assert l2_persist.prepare_markov_l2_persist(w2) is False
    assert rt_limit_err.clear_error_calls == 1
    # Disabled device is not retried.
    assert l2_persist.prepare_markov_l2_persist(w2) is False
    assert len(rt_limit_err.set_limit_calls) == 1

    # cudaStreamSetAttribute enable error -> clears error, skips reset, disables.
    rt_stream_err = _FakeCudaL2Runtime(stream_attr_statuses=[1])
    _install_fake_l2_runtime(monkeypatch, rt_stream_err, capturing=False)
    with l2_persist.markov_l2_persist_window(w2):
        pass
    assert rt_stream_err.clear_error_calls == 1
    assert len(rt_stream_err.stream_attr_calls) == 1
    # Subsequent window is a no-op because device is now disabled.
    with l2_persist.markov_l2_persist_window(w2):
        pass
    assert len(rt_stream_err.stream_attr_calls) == 1


def test_fused_markov_samplers_bracket_steps_with_l2_persist_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify both `FusedMarkovSampler` and `FusedMarkovChainSampler` enable
    the L2 persist window before step 0 and reset `num_bytes=0` after the loop."""
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "1")
    monkeypatch.setenv("VLLM_DSPARK_FUSED_MARKOV", "1")
    monkeypatch.setenv("VLLM_DSPARK_SHARDED_FUSED_MARKOV", "1")

    rt = _FakeCudaL2Runtime(max_persisting=64 << 20, max_window=64 << 20)
    _install_fake_l2_runtime(monkeypatch, rt, capturing=False, stream_ptr=0x77770000)

    vocab, rank, n_spec, num_reqs = 256, 64, 3, 2
    w2_fp8 = _make_fake_cuda_weight((vocab, rank), torch.float8_e4m3fn)
    w2_scale = _make_fake_cuda_weight((vocab,), torch.float32)
    w1_weight = _make_fake_cuda_weight((vocab, rank), torch.bfloat16)

    events: list[str] = []

    def _record_enable_and_reset():
        orig = rt.cudaStreamSetAttribute

        def _wrapped(stream: Any, attr: int, attr_val_ptr: Any) -> int:
            win = attr_val_ptr._obj.accessPolicyWindow
            nb = int(win.num_bytes)
            if nb == 0:
                events.append("l2_reset")
            elif int(win.hitProp) == l2_persist._CUDA_ACCESS_PROPERTY_STREAMING:
                events.append("l2_demote")
            else:
                events.append("l2_enable")
            return orig(stream, attr, attr_val_ptr)

        rt.cudaStreamSetAttribute = _wrapped  # type: ignore[method-assign]

    _record_enable_and_reset()

    class _FakeKernel:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def __getitem__(self, grid: Any):
            def _launch(*args: Any, **kwargs: Any) -> None:
                events.append(self._tag)

            return _launch

    # --- 1) DeepSeek-V4.1 `FusedMarkovSampler.__call__` ---
    monkeypatch.setattr(
        nv_mk.triton, "next_power_of_2", next_power_of_2, raising=False
    )
    monkeypatch.setattr(
        nv_mk, "_sm120_fused_markov_w2_sample_low_m_kernel", _FakeKernel("nv_w2")
    )
    monkeypatch.setattr(nv_mk, "_markov_select_kernel", _FakeKernel("nv_sel"))
    sampler = nv_mk.FusedMarkovSampler(
        max_num_reqs=4,
        vocab_size=vocab,
        rank=rank,
        dtype=torch.bfloat16,
        num_steps=n_spec,
    )
    model = SimpleNamespace(
        markov_bias_weight_fp8=lambda: (w2_fp8, w2_scale),
        markov_bias_weight=lambda: None,
        compute_draft_logits=lambda h: _make_fake_cuda_weight(
            (num_reqs * n_spec, vocab), torch.bfloat16
        ),
        markov_embed=lambda ids: _make_fake_cuda_weight(
            (num_reqs, rank), torch.bfloat16
        ),
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w1_weight))
        ),
    )
    spec = SimpleNamespace(
        model=model,
        draft_logits=SimpleNamespace(
            row_mapping=None,
            values=torch.empty((4, n_spec, vocab), dtype=torch.bfloat16),
        ),
        use_fp64_gumbel=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        _d2t_scatter_index=None,
        num_draft_steps=n_spec,
        num_speculative_steps=n_spec,
        sample_indices=torch.arange(num_reqs * n_spec),
        input_buffers=SimpleNamespace(input_ids=torch.zeros(4, dtype=torch.int64)),
        _anchor_idx=torch.arange(4),
        use_confidence_head=False,
        sample_idx_mapping=torch.zeros(num_reqs * n_spec, dtype=torch.int32),
        sample_pos=torch.zeros(num_reqs * n_spec, dtype=torch.int32),
        temperature=torch.zeros(4, dtype=torch.float32),
        seeds=torch.zeros(4, dtype=torch.int64),
        draft_tokens=torch.zeros((4, n_spec), dtype=torch.int64),
    )
    assert sampler(spec, num_reqs, torch.empty((num_reqs * n_spec, 8))) is True
    assert events == [
        "l2_enable",
        "nv_w2",
        "nv_sel",
        "nv_w2",
        "nv_sel",
        "l2_demote",
        "nv_w2",
        "nv_sel",
        "l2_reset",
    ]

    # --- 2) Generalized `FusedMarkovChainSampler.run` ---
    events.clear()
    monkeypatch.setattr(
        v1_mk,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda fam: fam == 120,
        ),
    )
    monkeypatch.setattr(
        v1_mk, "_sm120_fused_markov_w2_sample_low_m_kernel", _FakeKernel("v1_w2")
    )
    monkeypatch.setattr(v1_mk, "_sm120_markov_select_kernel", _FakeKernel("v1_sel"))
    v1_sampler = v1_mk.FusedMarkovChainSampler(
        max_num_reqs=4,
        num_steps=n_spec,
        vocab_size=vocab,
        device=torch.device("cpu"),
        markov_rank=rank,
        embed_dtype=torch.bfloat16,
        record_markov_embeds=False,
    )
    v1_spec = SimpleNamespace(
        model=model,
        draft_logits=SimpleNamespace(
            row_mapping=None,
            values=torch.empty((4, n_spec, vocab), dtype=torch.bfloat16),
        ),
        use_confidence_head=False,
        _sharded_sequential_comm=None,
        temperature=torch.zeros(4, dtype=torch.float32),
        seeds=torch.zeros(4, dtype=torch.int64),
        _markov_step=lambda prev, h, st: (
            _make_fake_cuda_weight((num_reqs, rank), torch.bfloat16),
            None,
        ),
    )
    ran, embeds = v1_sampler.run(
        v1_spec,
        base_logits=_make_fake_cuda_weight((num_reqs, n_spec, vocab), torch.bfloat16),
        hidden=torch.empty((num_reqs * n_spec, 8), dtype=torch.bfloat16),
        prev=torch.zeros(num_reqs, dtype=torch.int64),
        idx_map=torch.zeros((num_reqs, n_spec), dtype=torch.int32),
        sample_pos=torch.zeros((num_reqs, n_spec), dtype=torch.int32),
        out_tokens=torch.zeros((num_reqs, n_spec), dtype=torch.int64),
    )
    assert ran is True
    assert embeds is None
    assert events == [
        "l2_enable",
        "v1_w2",
        "v1_sel",
        "v1_w2",
        "v1_sel",
        "l2_demote",
        "v1_w2",
        "v1_sel",
        "l2_reset",
    ]
