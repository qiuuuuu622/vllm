# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 Low-Concurrency DSpark & ZeroCopy GEMV v2 opt-ins:
1. `VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV` (`off | ungated | all`) +
   `VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M`: bypasses eligible SM120 MXFP8
   `decode_gemv` layers (`<=32 MiB`, unpadded K, `B12X_ZERO_COPY_DECODE_GEMV=1`)
   to FlashInfer b12x ZeroCopy MXFP8 GEMV v2, with coherent L2 weight prefetch
   (`weight_prefetch.py` + `model.py`) and `(6, 12)` warmup coverage.
2. Scoped `VLLM_DSPARK_MARKOV_L2_PERSIST` fix: demotes persisting `markov_w2`
   lines to `STREAMING` in-stream on the final Markov step (`step == n_spec - 1`,
   CUDA-Graph capture-safe) and skips persisting for `n_spec <= 1`.
3. `VLLM_DSPARK_MARKOV_LOWM_OPT=1`: SM120 low-C (`1 <= M <= 8`) register-optimal
   sub-tiled (`BLOCK_V=256/SUB_V=32`, `BLOCK_P` halved) DSpark Markov v2 kernel
   with per-step L2 eviction hints in both `ops/fused_markov.py` and
   `v1/worker/gpu/spec_decode/dspark/fused_markov.py`, plus fused draft NVFP4
   lm_head gather+amax handoff in `FusedMarkovSampler`.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import importlib.machinery
import inspect
import math
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn


def _install_optional_cpu_test_stubs() -> None:
    """Stub optional host-only packages absent in minimal macOS CPU venvs."""

    class _StubType(type):
        def __getattr__(cls, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _StubType(name, (), {})

    class _StubBase(metaclass=_StubType):
        def __init_subclass__(cls, **kwargs: Any) -> None:
            pass

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __class_getitem__(cls, item: Any) -> Any:
            return cls

    def _make_stub(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

        def _ga(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _StubType(attr, (_StubBase,), {})

        mod.__getattr__ = _ga  # type: ignore[attr-defined]
        return mod

    try:
        import scipy.optimize  # noqa: F401
    except ImportError:
        for mod_name in list(sys.modules):
            if mod_name == "scipy" or mod_name.startswith("scipy."):
                sys.modules.pop(mod_name, None)
        sys.modules["scipy"] = _make_stub("scipy")
        sys.modules["scipy.optimize"] = _make_stub("scipy.optimize")

    for _ in range(80):
        try:
            import vllm.envs  # noqa: F401
            import vllm.model_executor.kernels.linear.decode_gemv  # noqa: F401
            import vllm.models.deepseek_v41  # noqa: F401
            import vllm.models.deepseek_v41.nvidia.model  # noqa: F401
            import vllm.models.deepseek_v41.nvidia.ops.fused_markov  # noqa: F401
            import vllm.models.deepseek_v41.nvidia.ops.weight_prefetch  # noqa: F401
            import vllm.utils.b12x  # noqa: F401
            import vllm.v1.worker.gpu.spec_decode.dspark.fused_markov  # noqa: F401
            import vllm.v1.worker.gpu.spec_decode.dspark.l2_persist  # noqa: F401

            return
        except ModuleNotFoundError as exc:
            missing = exc.name
            if not missing or missing.startswith("vllm"):
                raise
            for mod_name in list(sys.modules):
                if mod_name == "vllm.models.deepseek_v41" or mod_name.startswith(
                    "vllm.models.deepseek_v41."
                ):
                    sys.modules.pop(mod_name, None)
            parts = missing.split(".")
            for i in range(1, len(parts) + 1):
                sub = ".".join(parts[:i])
                if sub not in sys.modules:
                    sys.modules[sub] = base64 if sub == "pybase64" else _make_stub(sub)


_install_optional_cpu_test_stubs()

import vllm.envs as envs  # noqa: E402
from vllm.envs_compile_factors import COMPILE_FACTORS  # noqa: E402
from vllm.model_executor.kernels.linear import decode_gemv  # noqa: E402
from vllm.models.deepseek_v41.nvidia.ops import fused_markov as nv_mk  # noqa: E402
from vllm.models.deepseek_v41.nvidia.ops import (  # noqa: E402
    weight_prefetch as wp,
)
from vllm.utils.b12x import b12x_warmup_token_counts  # noqa: E402
from vllm.utils.math_utils import cdiv, next_power_of_2  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dspark import fused_markov as v1_mk  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dspark import l2_persist  # noqa: E402

pytestmark = pytest.mark.cpu_test


class _FakeCudaTensor(torch.Tensor):
    """CPU tensor reporting `is_cuda=True` for unit-testing CUDA dispatch."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_cuda_like(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def _make_fake_packed_weight(
    n: int, k: int, *, padded_k: int | None = None
) -> SimpleNamespace:
    pk = k if padded_k is None else padded_k
    vals = _as_cuda_like(torch.empty((n, pk), dtype=torch.uint8))
    scales = _as_cuda_like(torch.empty((n, pk // 32), dtype=torch.uint8))
    return SimpleNamespace(
        in_features=k,
        padded_in_features=pk,
        out_features=n,
        weight=SimpleNamespace(values=vals, scale_mma=scales),
    )


def _make_decode_gemv_layer(
    n: int,
    k: int,
    *,
    padded_k: int | None = None,
    pairs: bool = False,
    policy: decode_gemv.DecodeGemvPolicy = decode_gemv.SM12X_DECODE_GEMV,
    scales_dtype: torch.dtype = torch.int32,
    has_packed: bool = True,
) -> tuple[nn.Module, list[tuple[str, int, int]]]:
    layer = nn.Module()
    calls: list[tuple[str, int, int]] = []

    def _fallback(_layer: nn.Module, x: torch.Tensor, _bias: None) -> torch.Tensor:
        calls.append(("fallback", int(x.shape[0]), int(x.shape[1])))
        return torch.zeros((x.shape[0], n), dtype=x.dtype)

    blocks = _as_cuda_like(torch.empty((n // 16, k // 32, 512), dtype=torch.uint8))
    if scales_dtype == torch.int32:
        scales = _as_cuda_like(torch.empty((n // 32, k // 32), dtype=torch.int32))
    else:
        scales = _as_cuda_like(torch.empty((n // 128, k // 128), dtype=torch.float32))
    gemv = decode_gemv._register_decode_gemv(layer, blocks, scales, policy, _fallback)
    gemv.pairs = pairs
    if has_packed:
        layer.b12x_mxfp8_packed_weight = _make_fake_packed_weight(
            n, k, padded_k=padded_k
        )
    return layer, calls


# ---------------------------------------------------------------------------
# 1. Env var registration, defaults & parsing
# ---------------------------------------------------------------------------


def test_new_env_flags_registered_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV",
        "VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M",
        "VLLM_DSPARK_MARKOV_LOWM_OPT",
        "B12X_ZERO_COPY_DECODE_GEMV",
        "B12X_ZERO_COPY_DECODE_GEMV_MAX_M",
    ):
        assert name in COMPILE_FACTORS, f"{name} missing from COMPILE_FACTORS"

    for name in (
        "VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV",
        "VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M",
        "VLLM_DSPARK_MARKOV_LOWM_OPT",
        "B12X_ZERO_COPY_DECODE_GEMV",
        "B12X_ZERO_COPY_DECODE_GEMV_MAX_M",
    ):
        monkeypatch.delenv(name, raising=False)

    assert envs.VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV == "off"
    assert envs.VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M == 0
    assert envs.VLLM_DSPARK_MARKOV_LOWM_OPT is False
    assert decode_gemv.sm120_decode_gemv_use_b12x_zcgemv_mode() == "off"
    assert decode_gemv.sm120_decode_gemv_b12x_zcgemv_max_m() == 0


def test_decode_gemv_zcgemv_mode_and_max_m_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for raw, expected in (
        ("", "off"),
        ("0", "off"),
        ("off", "off"),
        ("false", "off"),
        ("none", "off"),
        ("1", "ungated"),
        ("true", "ungated"),
        ("on", "ungated"),
        ("ungated", "ungated"),
        ("all", "all"),
        ("gated", "all"),
    ):
        monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", raw)
        assert decode_gemv.sm120_decode_gemv_use_b12x_zcgemv_mode() == expected

    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "bogus")
    with pytest.raises(ValueError, match="VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV"):
        decode_gemv.sm120_decode_gemv_use_b12x_zcgemv_mode()

    # Must stay 0 unless FlashInfer B12X_ZERO_COPY_DECODE_GEMV=1 is also active.
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "ungated")
    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV", "0")
    assert decode_gemv.sm120_decode_gemv_b12x_zcgemv_max_m() == 0

    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV", "1")
    monkeypatch.delenv("B12X_ZERO_COPY_DECODE_GEMV_MAX_M", raising=False)
    monkeypatch.delenv("VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M", raising=False)
    assert decode_gemv.sm120_decode_gemv_b12x_zcgemv_max_m() == 12

    # Clamped by FlashInfer ceiling.
    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV_MAX_M", "6")
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M", "12")
    assert decode_gemv.sm120_decode_gemv_b12x_zcgemv_max_m() == 6

    # Lower vLLM cap tightens below FlashInfer ceiling.
    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV_MAX_M", "12")
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M", "8")
    assert decode_gemv.sm120_decode_gemv_b12x_zcgemv_max_m() == 8


# ---------------------------------------------------------------------------
# 2. decode_gemv -> b12x ZeroCopy MXFP8 GEMV v2 dispatch & guards
# ---------------------------------------------------------------------------


def test_decode_gemv_bypass_eligibility_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV", "1")
    monkeypatch.delenv("B12X_ZERO_COPY_DECODE_GEMV_MAX_M", raising=False)
    monkeypatch.delenv("VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M", raising=False)
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "ungated")

    # Eligible SM120 MXFP8 unpadded shapes (fused_wqa_wkv, shared_down_tp1, wq_b).
    wqa_layer, _ = _make_decode_gemv_layer(2112, 5120)
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(wqa_layer, 6) is True
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(wqa_layer, 12) is True
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(wqa_layer, 13) is False
    # Never bypass inverse_rope (wo_a).
    assert (
        decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(wqa_layer, 6, rope=True)
        is False
    )

    # Padded-K layer (TP8 shared_down 5120x288 padded to 384) MUST stay on decode_gemv!
    sd_tp8, _ = _make_decode_gemv_layer(5120, 288, padded_k=384)
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(sd_tp8, 6) is False

    # Block-FP8 layer MUST stay on decode_gemv!
    blk_fp8, _ = _make_decode_gemv_layer(
        2048,
        5120,
        policy=decode_gemv.SM12X_BLOCK_FP8_DECODE_GEMV,
        scales_dtype=torch.float32,
    )
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(blk_fp8, 6) is False

    # Non-b12x layer (no b12x_mxfp8_packed_weight) MUST stay on decode_gemv!
    no_packed, _ = _make_decode_gemv_layer(2112, 5120, has_packed=False)
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(no_packed, 6) is False

    # Gated shared_gu (4608x5120): stays on fused fp8_gemv in ungated mode,
    # bypasses to b12x + silu_and_mul_with_clamp in all mode.
    sgu_tp1, _ = _make_decode_gemv_layer(4608, 5120, pairs=True)
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(sgu_tp1, 6) is False
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "all")
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(sgu_tp1, 6) is True
    assert decode_gemv.decode_gemv_bypasses_layer_to_b12x_zcgemv(sgu_tp1, 13) is False


def test_decode_gemv_runtime_routing_plain_and_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fp8_calls: list[tuple[int, bool]] = []

    @dataclass(frozen=True)
    class _FakeGatedSilu:
        limit: float
        alpha: float = 1.0
        beta: float = 0.0

    def _fake_fp8_gemv(x: torch.Tensor, *_args: Any, **kwargs: Any) -> torch.Tensor:
        gated = kwargs.get("gated") is not None
        fp8_calls.append((int(x.shape[0]), gated))
        out_cols = 4608 // 2 if gated else 2112
        return torch.zeros((x.shape[0], out_cols), dtype=x.dtype)

    fake_fp8_mod = types.ModuleType(
        "vllm.model_executor.kernels.linear.cute_dsl.fp8_gemv"
    )
    fake_fp8_mod.fp8_gemv = _fake_fp8_gemv  # type: ignore[attr-defined]
    fake_fp8_mod.GatedSilu = _FakeGatedSilu  # type: ignore[attr-defined]
    fake_fp8_mod.TILE_ROWS = 16  # type: ignore[attr-defined]
    fake_fp8_mod.GROUP = 32  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.cute_dsl.fp8_gemv",
        fake_fp8_mod,
    )

    # Plain linear layer (fused_wqa_wkv 2112x5120).
    wqa, wqa_fb = _make_decode_gemv_layer(2112, 5120)
    monkeypatch.setattr(wqa.decode_gemv, "split", lambda x, gated=False: (True, None))

    x6 = torch.zeros((6, 5120), dtype=torch.bfloat16)
    x16 = torch.zeros((16, 5120), dtype=torch.bfloat16)

    # Default OFF -> fp8_gemv runs for M=6.
    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV", "1")
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "off")
    wqa.decode_gemv(x6)
    assert fp8_calls == [(6, False)]
    assert wqa_fb == []

    # Enabled ungated -> M=6 bypasses to b12x fallback; M=16 stays on fp8_gemv.
    fp8_calls.clear()
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "ungated")
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M", "8")
    wqa.decode_gemv(x6)
    wqa.decode_gemv(x16)
    assert wqa_fb == [("fallback", 6, 5120)]
    assert fp8_calls == [(16, False)]

    # Gated shared_gu (4608x5120): ungated keeps fp8_gemv, all bypasses to fallback.
    sgu, sgu_fb = _make_decode_gemv_layer(4608, 5120, pairs=True)
    monkeypatch.setattr(sgu.decode_gemv, "split", lambda x, gated=False: (True, None))
    from vllm.model_executor.layers import activation as act_mod

    silu_calls: list[tuple[int, int, int]] = []

    def _fake_silu(
        gate_up: torch.Tensor,
        limit: float,
        alpha: float,
        beta: float,
        *,
        padded_width: int = 0,
    ) -> torch.Tensor:
        silu_calls.append((int(gate_up.shape[0]), int(gate_up.shape[1]), padded_width))
        return torch.zeros(
            (gate_up.shape[0], padded_width or gate_up.shape[1] // 2),
            dtype=gate_up.dtype,
        )

    monkeypatch.setattr(act_mod, "silu_and_mul_with_clamp", _fake_silu)
    act = _FakeGatedSilu(limit=7.0, alpha=1.0, beta=0.0)

    fp8_calls.clear()
    sgu.decode_gemv.gated_silu(x6, act)
    assert fp8_calls == [(6, True)]
    assert sgu_fb == []
    assert silu_calls == []

    fp8_calls.clear()
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "all")
    sgu.decode_gemv.gated_silu(x6, act, padded_width=2304)
    assert fp8_calls == []
    assert sgu_fb == [("fallback", 6, 5120)]
    assert silu_calls == [(6, 4608, 2304)]


def test_weight_prefetch_coherence_and_warmup_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV", "1")
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "ungated")
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M", "8")
    monkeypatch.setattr(wp, "_in_device_memory", lambda _addr: True)

    wqa, _ = _make_decode_gemv_layer(2112, 5120)
    sgu, _ = _make_decode_gemv_layer(4608, 5120, pairs=True)
    sd_tp8, _ = _make_decode_gemv_layer(5120, 288, padded_k=384)

    # Bypassed plain linear -> packed b12x tensors; gated & padded-K -> decode_gemv!
    wqa_zc = list(wp._module_weights(wqa, use_gemv=True, prefer_b12x_zcgemv=True))
    assert wqa_zc == [
        wqa.b12x_mxfp8_packed_weight.weight.values,
        wqa.b12x_mxfp8_packed_weight.weight.scale_mma,
    ]
    wqa_dg = list(wp._module_weights(wqa, use_gemv=True, prefer_b12x_zcgemv=False))
    assert wqa_dg == [wqa.decode_gemv.blocks, wqa.decode_gemv.scales]

    sgu_zc = list(wp._module_weights(sgu, use_gemv=True, prefer_b12x_zcgemv=True))
    assert sgu_zc == [sgu.decode_gemv.blocks, sgu.decode_gemv.scales]

    sd_zc = list(wp._module_weights(sd_tp8, use_gemv=True, prefer_b12x_zcgemv=True))
    assert sd_zc == [sd_tp8.decode_gemv.blocks, sd_tp8.decode_gemv.scales]

    # LayerWeightPrefetch 3-bucket dispatch: zcgemv_tables / tables / packed_tables.
    launched: list[str] = []

    class _FakeTable:
        num_chunks = 1

        def __init__(self, label: str) -> None:
            self.label = label

        def launch(self) -> None:
            launched.append(self.label)

    class _FakeStream:
        def wait_stream(self, _other: Any) -> None:
            pass

    pf = wp.LayerWeightPrefetch([wqa], [sgu, sd_tp8], max_rows=288)
    pf._zcgemv_max_rows = 8
    pf.tables = {"attention": _FakeTable("gemv")}  # type: ignore[assignment]
    pf.zcgemv_tables = {"attention": _FakeTable("zcgemv")}  # type: ignore[assignment]
    pf.packed_tables = {"attention": _FakeTable("packed")}  # type: ignore[assignment]
    pf.stream = _FakeStream()  # type: ignore[assignment]
    monkeypatch.setattr(wp, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    pf.launch("attention", num_tokens=6)
    pf.launch("attention", num_tokens=16)
    pf.launch("attention", num_tokens=64)
    assert launched == ["zcgemv", "gemv", "packed"]

    # Warmup buckets include (6, 12) when B12X_ZERO_COPY_DECODE_GEMV=1.
    counts_on = b12x_warmup_token_counts(max_tokens=64, cudagraph_capture_sizes=(1, 4))
    assert 6 in counts_on and 12 in counts_on
    counts_small = b12x_warmup_token_counts(max_tokens=8, cudagraph_capture_sizes=(1,))
    assert 6 in counts_small and 12 not in counts_small

    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV", "0")
    counts_off = b12x_warmup_token_counts(max_tokens=64, cudagraph_capture_sizes=(1, 4))
    assert 6 not in counts_off and 12 not in counts_off


# ---------------------------------------------------------------------------
# 3. Scoped VLLM_DSPARK_MARKOV_L2_PERSIST final-step STREAMING demotion
# ---------------------------------------------------------------------------


class _FakeCudaL2Rt:
    def __init__(self, *, max_persist: int = 64 << 20, max_window: int = 64 << 20):
        self.max_persist = max_persist
        self.max_window = max_window
        self.limit = 0
        self.stream_attrs: list[dict[str, Any]] = []

    def cudaDeviceGetAttribute(self, out_ptr: Any, attr: int, dev_idx: int) -> int:
        if attr == l2_persist._CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE:
            out_ptr._obj.value = self.max_persist
            return 0
        if attr == l2_persist._CUDA_DEV_ATTR_MAX_ACCESS_POLICY_WINDOW_SIZE:
            out_ptr._obj.value = self.max_window
            return 0
        return 1

    def cudaDeviceGetLimit(self, out_ptr: Any, limit: int) -> int:
        out_ptr._obj.value = self.limit
        return 0

    def cudaDeviceSetLimit(self, limit: int, val: Any) -> int:
        self.limit = int(val.value)
        return 0

    def cudaStreamSetAttribute(self, stream_ptr: Any, attr: int, val_ptr: Any) -> int:
        win = val_ptr._obj.accessPolicyWindow
        self.stream_attrs.append(
            {
                "stream": int(stream_ptr.value or 0),
                "attr": int(attr),
                "base_ptr": int(win.base_ptr or 0),
                "num_bytes": int(win.num_bytes),
                "hitRatio": float(win.hitRatio),
                "hitProp": int(win.hitProp),
                "missProp": int(win.missProp),
            }
        )
        return 0

    def clear_error(self) -> None:
        pass


def test_l2_persist_demotes_to_streaming_on_final_step_and_skips_single_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "1")
    rt = _FakeCudaL2Rt()
    l2_persist._reset_state_for_tests()
    monkeypatch.setattr(l2_persist, "_load_cuda_l2_runtime", lambda: rt)
    monkeypatch.setattr(l2_persist, "_is_stream_capturing", lambda _dev: False)
    monkeypatch.setattr(l2_persist, "_current_stream_ptr", lambda _dev: 0xABCD)
    monkeypatch.setattr(l2_persist, "_device_index", lambda _w: 0)

    w2 = _as_cuda_like(torch.empty((4096, 256), dtype=torch.float8_e4m3fn))
    assert l2_persist.prepare_markov_l2_persist(w2) is True

    # num_steps == 1: no reuse -> skip persisting window completely.
    with l2_persist.markov_l2_persist_window(w2, num_steps=1) as win1:
        win1.demote_to_streaming()
    assert rt.stream_attrs == []

    # Multi-step (K=5) under CUDA Graph capture: PERSISTING -> STREAMING -> reset(0).
    monkeypatch.setattr(l2_persist, "_is_stream_capturing", lambda _dev: True)
    with l2_persist.markov_l2_persist_window(w2, num_steps=5) as win5:
        for step in range(5):
            if step == 4:
                win5.demote_to_streaming()
                # Idempotent second call must not emit duplicate attr.
                win5.demote_to_streaming()

    assert len(rt.stream_attrs) == 3
    enable, demote, reset = rt.stream_attrs
    assert enable["base_ptr"] == w2.data_ptr()
    assert enable["num_bytes"] == w2.nbytes
    assert enable["hitProp"] == l2_persist._CUDA_ACCESS_PROPERTY_PERSISTING
    assert enable["missProp"] == l2_persist._CUDA_ACCESS_PROPERTY_STREAMING

    assert demote["base_ptr"] == w2.data_ptr()
    assert demote["num_bytes"] == w2.nbytes
    assert demote["hitRatio"] == pytest.approx(1.0)
    assert demote["hitProp"] == l2_persist._CUDA_ACCESS_PROPERTY_STREAMING
    assert demote["missProp"] == l2_persist._CUDA_ACCESS_PROPERTY_NORMAL

    assert reset["num_bytes"] == 0
    assert reset["hitProp"] == l2_persist._CUDA_ACCESS_PROPERTY_NORMAL


# ---------------------------------------------------------------------------
# 4. VLLM_DSPARK_MARKOV_LOWM_OPT=1 dispatch, math equivalence & AST audit
# ---------------------------------------------------------------------------


def test_lowm_v2_block_selection_and_triton_ast_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_LOWM_OPT", "0")
    for m in range(1, 10):
        assert nv_mk._sm120_fused_markov_low_m_v2_block(m) is None
        assert v1_mk._sm120_fused_markov_low_m_v2_block(m) is None

    monkeypatch.setenv("VLLM_DSPARK_MARKOV_LOWM_OPT", "1")
    expected = {1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 6: 8, 7: 8, 8: 8, 9: None, 16: None}
    for m, exp in expected.items():
        assert nv_mk._sm120_fused_markov_low_m_v2_block(m) == exp
        assert v1_mk._sm120_fused_markov_low_m_v2_block(m) == exp

    # Static AST audit: no early return inside dynamic `if` in Triton helpers,
    # and both v2 kernels emit explicit L2 eviction_policy hints.
    for mod in (nv_mk, v1_mk):
        meta_fn = getattr(mod._sm120_load_row_meta, "fn", mod._sm120_load_row_meta)
        meta_src = inspect.getsource(meta_fn)
        tree = ast.parse(meta_src)
        func_node = tree.body[0]
        assert isinstance(func_node, ast.FunctionDef)
        for node in func_node.body[:-1]:
            for sub in ast.walk(node):
                assert not isinstance(sub, ast.Return), (
                    f"{mod.__name__}._sm120_load_row_meta must not return "
                    "inside a dynamic if block"
                )
        v2_fn = getattr(
            mod._sm120_fused_markov_w2_sample_low_m_v2_kernel,
            "fn",
            mod._sm120_fused_markov_w2_sample_low_m_v2_kernel,
        )
        v2_src = inspect.getsource(v2_fn)
        assert 'eviction_policy="evict_last"' in v2_src
        assert 'eviction_policy="evict_first"' in v2_src
        merge_fn = getattr(
            mod._sm120_markov_subtile_merge, "fn", mod._sm120_markov_subtile_merge
        )
        merge_src = inspect.getsource(merge_fn)
        assert 'eviction_policy="evict_first"' in merge_src


def test_subtiled_online_softmax_and_greedy_math_equivalence() -> None:
    """Prove exact equivalence between single-pass BLOCK_V=256 reduction and
    V_SUBS=8 x SUB_V=32 online-softmax / left-tie-break greedy merge,
    including non-multiple VOCAB tail sub-tiles and exact cross-subtile ties."""
    torch.manual_seed(202612)
    vocab = 1000  # Not a multiple of 256 -> last block has 24 masked tail rows
    rank = 256
    block_v = 256
    sub_v = 32
    v_subs = block_v // sub_v
    num_blocks = cdiv(vocab, block_v)
    log2e = math.log2(math.e)

    w2_bf16 = (torch.randn((vocab, rank), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    w2_fp8, w2_scale = nv_mk.quantize_markov_w2_fp8(w2_bf16)

    for w_mode in ("bf16", "fp8"):
        for num_reqs in (1, 5, 8):
            embed = (torch.randn((num_reqs, rank)) * 0.3).to(torch.bfloat16)
            base = (torch.randn((num_reqs, vocab)) * 1.5).to(torch.bfloat16)
            # Inject exact ties across sub-tile boundary (v=31 and v=32) on row 0.
            if w_mode == "bf16":
                w2_eff = w2_bf16.float()
            else:
                w2_eff = w2_fp8.to(torch.bfloat16).float() * w2_scale[:, None]
            bias = (embed.float() @ w2_eff.t()).to(torch.bfloat16).float()
            # Force logits[0, 31] == logits[0, 32] == +20.0 (exact tie!).
            base[0, 31] = torch.tensor(20.0 - float(bias[0, 31]), dtype=torch.bfloat16)
            base[0, 32] = torch.tensor(20.0 - float(bias[0, 32]), dtype=torch.bfloat16)
            logits_bf16 = (base.float() + bias).to(torch.bfloat16)

            for temp in (0.0, 0.7):
                for b in range(num_blocks):
                    v0 = b * block_v
                    v1 = min(v0 + block_v, vocab)
                    ref_slice = logits_bf16[:, v0:v1].float()
                    if temp == 0.0:
                        ref_max, ref_rel = ref_slice.max(dim=-1)
                        ref_arg = ref_rel + v0
                    else:
                        ref_scaled = ref_slice * (log2e / temp)
                        ref_max = ref_scaled.max(dim=-1).values
                        ref_sum = torch.exp2(ref_scaled - ref_max[:, None]).sum(dim=-1)

                    # Simulate V_SUBS=8 x SUB_V=32 online merge (including empty tail!).
                    run_max = torch.full(
                        (num_reqs,), -float("inf"), dtype=torch.float32
                    )
                    run_sum = torch.zeros((num_reqs,), dtype=torch.float32)
                    run_arg = torch.full((num_reqs,), v0, dtype=torch.int32)
                    for vs in range(v_subs):
                        sv0 = v0 + vs * sub_v
                        rv = torch.arange(sv0, sv0 + sub_v)
                        vmask = rv < vocab
                        sub_logits = torch.full(
                            (num_reqs, sub_v), -float("inf"), dtype=torch.float32
                        )
                        valid_n = int(vmask.sum().item())
                        if valid_n > 0:
                            sub_logits[:, :valid_n] = logits_bf16[
                                :, sv0 : sv0 + valid_n
                            ].float()
                        if temp == 0.0:
                            s_val, s_idx = sub_logits.max(dim=-1)
                            take = s_val > run_max
                            run_arg = torch.where(
                                take, (sv0 + s_idx).to(torch.int32), run_arg
                            )
                            run_max = torch.where(take, s_val, run_max)
                        else:
                            scaled = torch.where(
                                vmask[None, :],
                                sub_logits * (log2e / temp),
                                torch.tensor(-float("inf")),
                            )
                            s_max = scaled.max(dim=-1).values
                            shifted = torch.where(
                                vmask[None, :] & (scaled > -float("inf")),
                                scaled - s_max[:, None],
                                torch.tensor(-float("inf")),
                            )
                            s_sum = torch.exp2(shifted).sum(dim=-1)
                            new_max = torch.maximum(run_max, s_max)
                            r_scale = torch.where(
                                run_max > -float("inf"),
                                torch.exp2(run_max - new_max),
                                torch.zeros_like(run_max),
                            )
                            s_scale = torch.where(
                                s_max > -float("inf"),
                                torch.exp2(s_max - new_max),
                                torch.zeros_like(s_max),
                            )
                            run_sum = run_sum * r_scale + s_sum * s_scale
                            run_max = new_max

                    assert not torch.isnan(run_max).any()
                    assert not torch.isnan(run_sum).any()
                    if temp == 0.0:
                        assert torch.equal(run_max, ref_max)
                        assert torch.equal(run_arg, ref_arg.to(torch.int32))
                    else:
                        assert torch.allclose(run_max, ref_max, atol=1e-6, rtol=1e-6)
                        assert torch.allclose(run_sum, ref_sum, atol=1e-5, rtol=1e-5)


def test_fused_markov_samplers_dispatch_v2_and_demote_l2_persist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab, rank, n_spec, num_reqs = 2048, 256, 5, 6
    monkeypatch.setenv("VLLM_DSPARK_FUSED_MARKOV", "1")
    monkeypatch.setenv("VLLM_DSPARK_SHARDED_FUSED_MARKOV", "1")
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_LOWM_OPT", "1")
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "1")

    # Stub CUDA L2 persist runtime to record enter -> demote -> exit.
    rt = _FakeCudaL2Rt()
    l2_persist._reset_state_for_tests()
    monkeypatch.setattr(l2_persist, "_load_cuda_l2_runtime", lambda: rt)
    monkeypatch.setattr(l2_persist, "_is_stream_capturing", lambda _dev: False)
    monkeypatch.setattr(l2_persist, "_current_stream_ptr", lambda _dev: 0xBEEF)
    monkeypatch.setattr(l2_persist, "_device_index", lambda _w: 0)

    # ---- Path A: ops/fused_markov.py (FusedMarkovSampler) ----
    nv_launches: list[tuple[str, tuple[int, ...], dict[str, Any]]] = []

    class _Recorder:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid: tuple[int, ...]):
            def _launch(*_args: Any, **kwargs: Any) -> None:
                nv_launches.append((self.tag, grid, kwargs))

            return _launch

    monkeypatch.setattr(
        nv_mk, "_sm120_fused_markov_w2_sample_low_m_v2_kernel", _Recorder("nv_v2")
    )
    monkeypatch.setattr(
        nv_mk, "_sm120_markov_select_greedy_kernel", _Recorder("nv_sel_greedy")
    )

    if not hasattr(nv_mk.triton, "next_power_of_2"):
        monkeypatch.setattr(
            nv_mk.triton, "next_power_of_2", next_power_of_2, raising=False
        )
    if not hasattr(nv_mk.triton, "cdiv"):
        monkeypatch.setattr(nv_mk.triton, "cdiv", cdiv, raising=False)

    sampler = nv_mk.FusedMarkovSampler(
        max_num_reqs=16,
        vocab_size=vocab,
        rank=rank,
        dtype=torch.bfloat16,
        num_steps=n_spec,
    )
    w2_fp8 = _as_cuda_like(torch.zeros((vocab, rank), dtype=torch.float8_e4m3fn))
    w2_scale = _as_cuda_like(torch.ones((vocab,), dtype=torch.float32))
    w1_weight = _as_cuda_like(torch.zeros((vocab, rank), dtype=torch.bfloat16))
    gather_called: list[int] = []
    ctx_called: list[int] = []

    def _gather(head_hidden: torch.Tensor, indices: torch.Tensor):
        gather_called.append(int(indices.shape[0]))
        return head_hidden[indices], torch.ones((1,), dtype=torch.float32)

    @contextlib.contextmanager
    def _scale_ctx(_hidden: torch.Tensor, scale: torch.Tensor | None):
        ctx_called.append(0 if scale is None else 1)
        yield

    model = SimpleNamespace(
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w1_weight))
        ),
        markov_bias_weight_fp8=lambda: (w2_fp8, w2_scale),
        markov_bias_weight=lambda: None,
        compute_draft_logits=lambda h: _as_cuda_like(
            torch.zeros((h.shape[0], vocab), dtype=torch.bfloat16)
        ),
        markov_embed=lambda ids: _as_cuda_like(
            torch.zeros((ids.shape[0], rank), dtype=torch.bfloat16)
        ),
    )
    spec = SimpleNamespace(
        model=model,
        draft_logits=None,  # Greedy HAS_CACHE=False path
        use_fp64_gumbel=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        _d2t_scatter_index=None,
        num_draft_steps=n_spec,
        num_speculative_steps=n_spec,
        sample_indices=torch.arange(num_reqs * n_spec, dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros((num_reqs * n_spec,), dtype=torch.int64)
        ),
        _anchor_idx=torch.arange(num_reqs, dtype=torch.int64) * n_spec,
        use_confidence_head=False,
        sample_idx_mapping=torch.zeros((num_reqs * n_spec,), dtype=torch.int64),
        temperature=torch.zeros((16,), dtype=torch.float32),
        draft_tokens=torch.zeros((16, n_spec), dtype=torch.int64),
        _gather_sample_hidden_for_logits=_gather,
        _draft_lm_head_act_scale_ctx=_scale_ctx,
    )
    head_hidden = _as_cuda_like(
        torch.zeros((num_reqs * n_spec, 16), dtype=torch.bfloat16)
    )

    assert sampler(spec, num_reqs, head_hidden) is True
    assert gather_called == [num_reqs * n_spec]
    assert ctx_called == [1]

    v2_calls = [c for c in nv_launches if c[0] == "nv_v2"]
    sel_calls = [c for c in nv_launches if c[0] == "nv_sel_greedy"]
    assert len(v2_calls) == n_spec
    assert len(sel_calls) == n_spec
    expected_blocks = cdiv(vocab, 256)
    expected_bp = next_power_of_2(expected_blocks)
    for step_idx, (_, grid, kw) in enumerate(v2_calls):
        assert grid == (expected_blocks,)
        assert kw["BLOCK_M"] == 8  # num_reqs=6 -> BLOCK_M=8
        assert kw["BLOCK_V"] == 256
        assert kw["SUB_V"] == 32
        assert kw["BLOCK_P"] == expected_bp
        assert kw["W2_IS_FP8"] is True
        assert kw["IS_LAST_STEP"] is (step_idx == n_spec - 1)
    for _, grid, kw in sel_calls:
        assert grid == (num_reqs,)
        assert kw["BLOCK_SIZE"] == 256
        assert kw["BLOCK_P"] == expected_bp

    # L2 persist emitted PERSISTING -> STREAMING (on final step) -> reset(0).
    assert [a["hitProp"] for a in rt.stream_attrs] == [
        l2_persist._CUDA_ACCESS_PROPERTY_PERSISTING,
        l2_persist._CUDA_ACCESS_PROPERTY_STREAMING,
        l2_persist._CUDA_ACCESS_PROPERTY_NORMAL,
    ]

    # ---- Path B: v1/worker/gpu/spec_decode/dspark/fused_markov.py ----
    rt.stream_attrs.clear()
    v1_launches: list[tuple[str, tuple[int, ...], dict[str, Any]]] = []

    class _V1Recorder:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid: tuple[int, ...]):
            def _launch(*_args: Any, **kwargs: Any) -> None:
                v1_launches.append((self.tag, grid, kwargs))

            return _launch

    monkeypatch.setattr(
        v1_mk, "_sm120_fused_markov_w2_sample_low_m_v2_kernel", _V1Recorder("v1_v2")
    )
    monkeypatch.setattr(v1_mk, "_sm120_markov_select_kernel", _V1Recorder("v1_sel"))
    monkeypatch.setattr(v1_mk.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        v1_mk.current_platform, "is_device_capability_family", lambda cap: cap == 120
    )

    chain = v1_mk.FusedMarkovChainSampler(
        max_num_reqs=16,
        num_steps=n_spec,
        vocab_size=vocab,
        device=torch.device("cpu"),
        markov_rank=rank,
        embed_dtype=torch.bfloat16,
    )
    base_logits = _as_cuda_like(
        torch.zeros((num_reqs, n_spec, vocab), dtype=torch.bfloat16)
    )
    cache_vals = _as_cuda_like(torch.zeros((16, n_spec, vocab), dtype=torch.bfloat16))
    hidden = _as_cuda_like(torch.zeros((num_reqs * n_spec, 16), dtype=torch.bfloat16))
    prev = torch.zeros((num_reqs,), dtype=torch.int64)
    idx_map = torch.arange(num_reqs, dtype=torch.int64)[:, None].expand(
        num_reqs, n_spec
    )
    sample_pos = torch.ones((num_reqs, n_spec), dtype=torch.int64)
    out_tokens = torch.zeros((num_reqs, n_spec), dtype=torch.int64)

    v1_spec = SimpleNamespace(
        model=model,
        draft_logits=SimpleNamespace(values=cache_vals, row_mapping=None),
        _sharded_sequential_comm=None,
        use_confidence_head=False,
        temperature=torch.full((16,), 0.7, dtype=torch.float32),
        seeds=torch.zeros((16,), dtype=torch.int64),
        _markov_step=lambda p, _h, _s: (model.markov_embed(p), None),
    )

    ran, embeds = chain.run(
        v1_spec, base_logits, hidden, prev, idx_map, sample_pos, out_tokens
    )
    assert ran is True and embeds is None
    v1_v2_calls = [c for c in v1_launches if c[0] == "v1_v2"]
    v1_sel_calls = [c for c in v1_launches if c[0] == "v1_sel"]
    assert len(v1_v2_calls) == n_spec
    assert len(v1_sel_calls) == n_spec
    for step_idx, (_, grid, kw) in enumerate(v1_v2_calls):
        assert grid == (expected_blocks,)
        assert kw["BLOCK_M"] == 8
        assert kw["BLOCK_V"] == 256
        assert kw["SUB_V"] == 32
        assert kw["BLOCK_P"] == expected_bp
        assert kw["W2_IS_FP8"] is True
        assert kw["IS_LAST_STEP"] is (step_idx == n_spec - 1)
    for _, grid, kw in v1_sel_calls:
        assert grid == (num_reqs,)
        assert kw["BLOCK_SIZE"] == 256
        assert kw["BLOCK_P"] == expected_bp
    assert [a["hitProp"] for a in rt.stream_attrs] == [
        l2_persist._CUDA_ACCESS_PROPERTY_PERSISTING,
        l2_persist._CUDA_ACCESS_PROPERTY_STREAMING,
        l2_persist._CUDA_ACCESS_PROPERTY_NORMAL,
    ]


def test_fused_markov_lowm_opt_off_and_high_m_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab, rank, n_spec = 2048, 256, 5
    if not hasattr(nv_mk.triton, "next_power_of_2"):
        monkeypatch.setattr(
            nv_mk.triton, "next_power_of_2", next_power_of_2, raising=False
        )
    if not hasattr(nv_mk.triton, "cdiv"):
        monkeypatch.setattr(nv_mk.triton, "cdiv", cdiv, raising=False)

    launches: list[tuple[str, dict[str, Any]]] = []

    class _Rec:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, _grid: tuple[int, ...]):
            def _launch(*_args: Any, **kwargs: Any) -> None:
                launches.append((self.tag, kwargs))

            return _launch

    monkeypatch.setattr(
        nv_mk, "_sm120_fused_markov_w2_sample_low_m_v2_kernel", _Rec("v2")
    )
    monkeypatch.setattr(nv_mk, "_sm120_fused_markov_w2_sample_low_m_kernel", _Rec("v1"))
    monkeypatch.setattr(nv_mk, "_sm120_fused_markov_w2_sample_kernel", _Rec("tc"))
    monkeypatch.setattr(nv_mk, "_sm120_markov_select_greedy_kernel", _Rec("sel"))
    monkeypatch.setenv("VLLM_DSPARK_FUSED_MARKOV", "1")
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_L2_PERSIST", "0")

    sampler = nv_mk.FusedMarkovSampler(
        max_num_reqs=16,
        vocab_size=vocab,
        rank=rank,
        dtype=torch.bfloat16,
        num_steps=n_spec,
    )
    w2_bf16 = _as_cuda_like(torch.zeros((vocab, rank), dtype=torch.bfloat16))
    w1_weight = _as_cuda_like(torch.zeros((vocab, rank), dtype=torch.bfloat16))
    model = SimpleNamespace(
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w1_weight))
        ),
        markov_bias_weight_fp8=lambda: None,
        markov_bias_weight=lambda: w2_bf16,
        compute_draft_logits=lambda h: _as_cuda_like(
            torch.zeros((h.shape[0], vocab), dtype=torch.bfloat16)
        ),
        markov_embed=lambda ids: _as_cuda_like(
            torch.zeros((ids.shape[0], rank), dtype=torch.bfloat16)
        ),
    )

    def _run(num_reqs: int) -> None:
        spec = SimpleNamespace(
            model=model,
            draft_logits=None,
            use_fp64_gumbel=False,
            acceptance_estimator=None,
            draft_watermarker=None,
            _d2t_scatter_index=None,
            num_draft_steps=n_spec,
            num_speculative_steps=n_spec,
            sample_indices=torch.arange(num_reqs * n_spec, dtype=torch.int64),
            input_buffers=SimpleNamespace(
                input_ids=torch.zeros((num_reqs * n_spec,), dtype=torch.int64)
            ),
            _anchor_idx=torch.arange(num_reqs, dtype=torch.int64) * n_spec,
            use_confidence_head=False,
            sample_idx_mapping=torch.zeros((num_reqs * n_spec,), dtype=torch.int64),
            temperature=torch.zeros((16,), dtype=torch.float32),
            draft_tokens=torch.zeros((16, n_spec), dtype=torch.int64),
        )
        head_hidden = _as_cuda_like(
            torch.zeros((num_reqs * n_spec, 16), dtype=torch.bfloat16)
        )
        assert sampler(spec, num_reqs, head_hidden) is True

    # Opt OFF + M=2 -> stays on v1 (BLOCK_V=128).
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_LOWM_OPT", "0")
    _run(2)
    assert [t for t, _ in launches if t != "sel"] == ["v1"] * n_spec
    assert all(kw["BLOCK_SIZE"] == 128 for t, kw in launches if t == "sel")

    # Opt ON + M=9 -> falls back cleanly to Tensor Core (BLOCK_V=128).
    launches.clear()
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_LOWM_OPT", "1")
    _run(9)
    assert [t for t, _ in launches if t != "sel"] == ["tc"] * n_spec
    assert all(kw["BLOCK_SIZE"] == 128 for t, kw in launches if t == "sel")


def test_model_collect_attn_prefetch_tensors_zcgemv_coherence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4DecoderLayer

    monkeypatch.setenv("B12X_ZERO_COPY_DECODE_GEMV", "1")
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "ungated")
    monkeypatch.setenv("VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M", "8")

    wqa, _ = _make_decode_gemv_layer(2112, 5120)
    wqb, _ = _make_decode_gemv_layer(4096, 1280)
    stub_layer = SimpleNamespace(
        attn=SimpleNamespace(
            fused_wqa_wkv=wqa,
            wq_b=wqb,
            compressor=None,
            indexer=None,
        ),
        hc_attn_fn=None,
    )

    t_low = DeepseekV4DecoderLayer._collect_attn_prefetch_tensors(stub_layer, 6)
    assert t_low == [
        wqa.b12x_mxfp8_packed_weight.weight.values,
        wqa.b12x_mxfp8_packed_weight.weight.scale_mma,
        wqb.b12x_mxfp8_packed_weight.weight.values,
        wqb.b12x_mxfp8_packed_weight.weight.scale_mma,
    ]
    t_mid = DeepseekV4DecoderLayer._collect_attn_prefetch_tensors(stub_layer, 16)
    assert t_mid == [
        wqa.decode_gemv.blocks,
        wqa.decode_gemv.scales,
        wqb.decode_gemv.blocks,
        wqb.decode_gemv.scales,
    ]
