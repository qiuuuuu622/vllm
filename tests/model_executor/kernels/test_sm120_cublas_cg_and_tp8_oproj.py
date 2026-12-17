# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 Piecewise CUDA Graph cuBLASLt MXFP8 & post-GEMM
quantization unblocking (`VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod
from vllm.model_executor.kernels.linear.mxfp8 import b12x_bmm as b12x_bmm_mod
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils import (
    mxfp8_activation as act_mod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.deepseek_v41.common.ops import query_quant as qquant_mod


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda=True` for host-only dispatch tests."""

    @staticmethod
    def __new__(cls, base: torch.Tensor) -> _FakeCudaTensor:
        return torch.Tensor._make_subclass(cls, base)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _make_fake_scaled_mm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_AVAILABLE", True)
    monkeypatch.setattr(b12x_mod, "_E8M0_DTYPE", torch.uint8)
    monkeypatch.setattr(
        b12x_mod,
        "_SCALING_TYPE",
        SimpleNamespace(BlockWise1x32=SimpleNamespace(value=1)),
    )
    monkeypatch.setattr(
        b12x_mod,
        "_SWIZZLE_TYPE",
        SimpleNamespace(SWIZZLE_32_4_4=SimpleNamespace(value=2)),
    )
    monkeypatch.setattr(b12x_mod.envs, "VLLM_BATCH_INVARIANT", False)


def _make_packed_weight(n: int, k: int) -> Any:
    w_val = _FakeCudaTensor(torch.zeros((n, k), dtype=b12x_mod.MXFP8_VALUE_DTYPE))
    scale_phys = _FakeCudaTensor(
        torch.full((1, (n + 127) // 128, k // 128, 32, 4, 4), 127, dtype=torch.uint8)
    )
    scale_mma = _FakeCudaTensor(scale_phys.permute(3, 4, 1, 5, 2, 0))
    return SimpleNamespace(
        out_features=n,
        in_features=k,
        padded_in_features=k,
        weight=SimpleNamespace(values=w_val, scale_mma=scale_mma),
    )


def _make_fake_row_quantizers():
    calls: list[str] = []

    def _empty_rows(rows: int, cols: int, *, device: torch.device) -> Any:
        m_tiles = (rows + 127) // 128
        base = torch.full(
            (1, m_tiles, cols // 128, 32, 4, 4), 127, dtype=torch.uint8, device=device
        )
        return SimpleNamespace(
            values=_FakeCudaTensor(
                torch.zeros(
                    (rows, cols), dtype=b12x_mod.MXFP8_VALUE_DTYPE, device=device
                )
            ),
            scale_rows=torch.zeros(
                (rows, cols // 32), dtype=torch.uint8, device=device
            ),
            scale_mma=base.permute(3, 4, 1, 5, 2, 0),
        )

    def _quant_rows(
        src: torch.Tensor,
        vals: torch.Tensor,
        scale_rows: torch.Tensor | None,
        scale_mma: torch.Tensor,
        *,
        expected_m: int,
    ) -> None:
        del src, vals, scale_rows, scale_mma, expected_m
        calls.append("cute")

    return _empty_rows, _quant_rows, calls


@pytest.mark.cpu_test
def test_cublas_in_cudagraph_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH"
    assert name in envs.environment_variables
    assert name in COMPILE_FACTORS
    assert name not in NOT_COMPILE_FACTORS

    monkeypatch.delenv(name, raising=False)
    assert envs.VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH is True
    for off_val in ("0", "false", "False", "no", "off"):
        monkeypatch.setenv(name, off_val)
        assert envs.VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH is False
    for on_val in ("1", "true", "True", "yes", "on"):
        monkeypatch.setenv(name, on_val)
        assert envs.VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH is True


@pytest.mark.cpu_test
def test_get_cublas_weight_views_capture_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_WARMED_DEVICES", set())
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "1")

    n, k, m = 512, 128, 1024
    layer = torch.nn.Module()
    pw = _make_packed_weight(n, k)

    # Uncached + unwarmed capture -> None (never build views during capture).
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(layer, pw, m, k, torch.bfloat16, None)
        is None
    )
    assert not hasattr(layer, "_cublas_mxfp8_weight_cache")

    # Even if device is warmed, uncached layer must still return None during capture.
    b12x_mod._CUBLAS_MXFP8_WARMED_DEVICES.add(0)
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(layer, pw, m, k, torch.bfloat16, None)
        is None
    )

    # Eager call populates _cublas_mxfp8_weight_cache.
    b12x_mod._CUBLAS_MXFP8_WARMED_DEVICES.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    eager_views = b12x_mod._get_cublas_mxfp8_weight_views(
        layer, pw, m, k, torch.bfloat16, None
    )
    assert eager_views is not None
    assert layer._cublas_mxfp8_weight_cache[0] == id(pw)

    # Cached but device NOT warmed -> capture returns None.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(layer, pw, m, k, torch.bfloat16, None)
        is None
    )

    # Cached AND device warmed -> capture returns exact cached views (zero allocations).
    b12x_mod._CUBLAS_MXFP8_WARMED_DEVICES.add(0)
    cap_views = b12x_mod._get_cublas_mxfp8_weight_views(
        layer, pw, m, k, torch.bfloat16, None
    )
    assert cap_views is not None
    assert cap_views[0] is eager_views[0]
    assert cap_views[1] is eager_views[1]

    # Different packed_weight object (cache miss) -> capture returns None.
    pw_other = _make_packed_weight(n, k)
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, pw_other, m, k, torch.bfloat16, None
        )
        is None
    )

    # Env gate OFF -> capture returns None even when warmed and cached.
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "0")
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(layer, pw, m, k, torch.bfloat16, None)
        is None
    )


@pytest.mark.cpu_test
def test_try_cublas_packed_and_prequantized_warmup_to_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_WARMED_DEVICES", set())
    monkeypatch.setattr(act_mod, "_SWIZZLED_QUANT_WARMED_KEYS", set())
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "1")
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "0")

    m, k, n = 1024, 128, 256
    layer = torch.nn.Module()
    pw = _make_packed_weight(n, k)
    layer.b12x_mxfp8_packed_weight = pw

    empty_rows, quant_rows, quant_calls = _make_fake_row_quantizers()
    monkeypatch.setattr(
        b12x_mod, "_get_b12x_row_quantizers", lambda: (empty_rows, quant_rows)
    )
    mm_calls: list[tuple[int, int]] = []

    def _fake_f_mm(a: torch.Tensor, b_t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        mm_calls.append((int(a.shape[0]), int(b_t.shape[1])))
        return torch.ones((int(a.shape[0]), int(b_t.shape[1])), dtype=torch.bfloat16)

    monkeypatch.setattr(b12x_mod, "_F_SCALED_MM", _fake_f_mm)

    inp_bf16 = _FakeCudaTensor(torch.zeros((m, k), dtype=torch.bfloat16))
    a_fp8 = _FakeCudaTensor(torch.zeros((m, k), dtype=b12x_mod.MXFP8_VALUE_DTYPE))
    sf_5d = _FakeCudaTensor(
        torch.full(((m + 127) // 128, k // 128, 32, 4, 4), 127, dtype=torch.uint8)
    )
    qa = QuantizedActivation(a_fp8, sf_5d, torch.bfloat16, a_fp8.shape, kMxfp8Dynamic)

    # Unwarmed capture rejects both packed and prequantized.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert b12x_mod._try_cublas_mxfp8_packed(layer, inp_bf16, pw, None) is None
    assert b12x_mod._try_cublas_mxfp8_prequantized(layer, qa, None) is None
    assert mm_calls == []

    # Eager prequantized run populates layer cache AND marks device 0 warmed.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    out_eager = b12x_mod._try_cublas_mxfp8_prequantized(layer, qa, None)
    assert out_eager is not None and out_eager.shape == (m, n)
    assert 0 in b12x_mod._CUBLAS_MXFP8_WARMED_DEVICES

    # Subsequent capture succeeds for both prequantized and packed!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    out_cap_preq = b12x_mod._try_cublas_mxfp8_prequantized(layer, qa, None)
    out_cap_pack = b12x_mod._try_cublas_mxfp8_packed(layer, inp_bf16, pw, None)
    assert out_cap_preq is not None and out_cap_preq.shape == (m, n)
    assert out_cap_pack is not None and out_cap_pack.shape == (m, n)
    assert quant_calls == ["cute"]
    assert mm_calls == [(m, n), (m, n), (m, n)]

    # Toggling VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH=0 immediately disables capture path.
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "0")
    assert b12x_mod._try_cublas_mxfp8_prequantized(layer, qa, None) is None
    assert b12x_mod._try_cublas_mxfp8_packed(layer, inp_bf16, pw, None) is None


@pytest.mark.cpu_test
def test_4band_swizzled_quant_capture_warmed_vs_unwarmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_WARMED_DEVICES", {0})
    monkeypatch.setattr(act_mod, "_SWIZZLED_QUANT_WARMED_KEYS", set())
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "1")
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "1")

    m, k, n = 1024, 256, 256
    layer = torch.nn.Module()
    pw = _make_packed_weight(n, k)
    layer.b12x_mxfp8_packed_weight = pw

    # Pre-populate layer weight cache eagerly.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(layer, pw, m, k, torch.bfloat16, None)
        is not None
    )

    empty_rows, quant_rows, quant_calls = _make_fake_row_quantizers()
    monkeypatch.setattr(
        b12x_mod, "_get_b12x_row_quantizers", lambda: (empty_rows, quant_rows)
    )
    monkeypatch.setattr(
        b12x_mod,
        "_F_SCALED_MM",
        lambda a, b_t, **kw: torch.zeros(
            (int(a.shape[0]), int(b_t.shape[1])), dtype=torch.bfloat16
        ),
    )
    monkeypatch.setattr(
        b12x_mod, "_ATEN_SCALED_MM_V2_OUT", lambda *a, out, **kw: out.zero_()
    )

    swiz_calls: list[int] = []

    def _fake_swiz(x: torch.Tensor, *, m_pad: int | None = None):
        m_out = int(x.shape[0]) if m_pad is None else int(m_pad)
        swiz_calls.append(m_out)
        if not torch.cuda.is_current_stream_capturing():
            act_mod._SWIZZLED_QUANT_WARMED_KEYS.add((0, int(x.shape[1])))
        codes = _FakeCudaTensor(
            torch.zeros((m_out, int(x.shape[1])), dtype=b12x_mod.MXFP8_VALUE_DTYPE)
        )
        sf = torch.full(
            (((m_out + 127) // 128) * (int(x.shape[1]) // 128) * 512,),
            127,
            dtype=torch.uint8,
        )
        return codes, sf

    monkeypatch.setattr(act_mod, "quantize_mxfp8_rows_swizzled", _fake_swiz)

    inp = _FakeCudaTensor(torch.zeros((m, k), dtype=torch.bfloat16))
    out_buf = _FakeCudaTensor(torch.empty((m, n), dtype=torch.bfloat16))

    # Capture BEFORE 4-band swizzled quant is warmed -> safely falls back to CuTe.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert b12x_mod._try_cublas_mxfp8_packed(layer, inp, pw, None) is not None
    assert (
        b12x_mod.apply_cublas_mxfp8_packed_linear_out(
            layer, inp, out_buf, allow_capture=True
        )
        is True
    )
    assert swiz_calls == []
    assert quant_calls == ["cute", "cute"]

    # Eager call warms (dev=0, k=256).
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert b12x_mod._try_cublas_mxfp8_packed(layer, inp, pw, None) is not None
    assert act_mod.is_quantize_mxfp8_rows_swizzled_warmed(inp.device, k)
    assert swiz_calls == [m]

    # Capture AFTER warming -> both packed and packed_out use 4-band swizzled quant!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert b12x_mod._try_cublas_mxfp8_packed(layer, inp, pw, None) is not None
    assert (
        b12x_mod.apply_cublas_mxfp8_packed_linear_out(
            layer, inp, out_buf, allow_capture=True
        )
        is True
    )
    assert swiz_calls == [m, m, m]
    assert quant_calls == ["cute", "cute"]

    # With VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH=0, packed_out(allow_capture=True) falls back
    # to CuTe row quantizer instead of 4-band during capture.
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "0")
    assert (
        b12x_mod.apply_cublas_mxfp8_packed_linear_out(
            layer, inp, out_buf, allow_capture=True
        )
        is True
    )
    assert swiz_calls == [m, m, m]
    assert quant_calls == ["cute", "cute", "cute"]


@pytest.mark.cpu_test
def test_query_quant_1launch_capture_warmed_vs_unwarmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qquant_mod, "_Q_KV_NORM_1LAUNCH_WARMED_KEYS", set())
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "1")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "1")
    monkeypatch.setattr(
        qquant_mod.current_platform, "is_arch_support_pdl", lambda: False
    )

    launched: list[str] = []

    class _FakeKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid: Any):
            def _run(*args: Any, **kwargs: Any) -> None:
                del args, kwargs
                launched.append(self.tag)

            return _run

    monkeypatch.setattr(
        qquant_mod, "_q_kv_norm_quant_1launch_kernel", _FakeKernel("1launch")
    )
    monkeypatch.setattr(qquant_mod, "_q_kv_norm_quant_kernel", _FakeKernel("2launch"))
    if not hasattr(qquant_mod.triton, "next_power_of_2"):
        monkeypatch.setattr(
            qquant_mod,
            "triton",
            SimpleNamespace(
                cdiv=lambda a, b: (a + b - 1) // b,
                next_power_of_2=lambda n: 1 << max(0, (int(n) - 1).bit_length()),
            ),
        )

    m, q_size, kv_size = 1024, 1536, 512
    qr = _FakeCudaTensor(torch.zeros((m, q_size), dtype=torch.bfloat16))
    kv = _FakeCudaTensor(torch.zeros((m, kv_size), dtype=torch.bfloat16))
    qw = _FakeCudaTensor(torch.ones((q_size,), dtype=torch.bfloat16))
    kvw = _FakeCudaTensor(torch.ones((kv_size,), dtype=torch.bfloat16))

    # Capture BEFORE warming -> safely falls back to 2-launch baseline kernel.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    qquant_mod.fused_q_kv_rmsnorm_quant(qr, kv, qw, kvw, 1e-6, b12x_zero_scale_127=True)
    assert launched == ["2launch"]

    # Eager run compiles and marks key warmed.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    qquant_mod.fused_q_kv_rmsnorm_quant(qr, kv, qw, kvw, 1e-6, b12x_zero_scale_127=True)
    assert launched == ["2launch", "1launch"]

    # Capture AFTER warming -> runs 1-launch kernel inside CUDA Graph!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    qquant_mod.fused_q_kv_rmsnorm_quant(qr, kv, qw, kvw, 1e-6, b12x_zero_scale_127=True)
    assert launched == ["2launch", "1launch", "1launch"]

    # Env gate OFF -> falls back to 2-launch during capture.
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "0")
    qquant_mod.fused_q_kv_rmsnorm_quant(qr, kv, qw, kvw, 1e-6, b12x_zero_scale_127=True)
    assert launched == ["2launch", "1launch", "1launch", "2launch"]


@pytest.mark.cpu_test
def test_inv_rope_contig_capture_warmed_vs_unwarmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(b12x_bmm_mod, "_INV_ROPE_CONTIG_WARMED_KEYS", set())
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "1")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "1")

    m, groups, hpg, n_group = 1024, 2, 2, 128
    k_group = hpg * 512
    packed = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=_FakeCudaTensor(
            torch.zeros((n_group, k_group, groups), dtype=b12x_mod.MXFP8_VALUE_DTYPE)
        ),
        scale_mma=_FakeCudaTensor(
            torch.zeros((32, 4, 1, 4, k_group // 128, groups), dtype=torch.uint8)
        ),
        num_groups=groups,
        out_features=n_group,
        in_features=k_group,
    )

    used_quantizer: list[str] = []

    class _FakeRows:
        def __init__(self, values, scale_rows, scale_mma):
            self.values = values
            self.scale_rows = scale_rows
            self.scale_mma = scale_mma

    fake_wo = SimpleNamespace(
        MXFP8Rows=_FakeRows,
        quantize_wo_a_input_inv_rope_mxfp8=lambda *a, **kw: (
            used_quantizer.append("b12x"),
            _FakeRows(torch.zeros((m, k_group, groups)), None, None),
        )[1],
    )
    monkeypatch.setattr(b12x_bmm_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)

    def _fake_contig(wo, o, positions, cos_sin_cache, *, groups, heads_per_group, **kw):
        del wo, o, kw
        used_quantizer.append("contig")
        if not torch.cuda.is_current_stream_capturing():
            b12x_bmm_mod._INV_ROPE_CONTIG_WARMED_KEYS.add(
                (
                    0,
                    int(groups),
                    int(heads_per_group),
                    positions.dtype,
                    cos_sin_cache.dtype,
                )
            )
        return _FakeRows(torch.zeros((m, k_group, groups)), None, None)

    monkeypatch.setattr(b12x_bmm_mod, "quantize_inv_rope_grouped_contig", _fake_contig)
    monkeypatch.setattr(
        b12x_bmm_mod,
        "_run_grouped_dense_gemm",
        lambda x_q, packed, **kw: torch.zeros(
            (m, packed.num_groups, packed.out_features), dtype=torch.bfloat16
        ),
    )

    o = _FakeCudaTensor(torch.zeros((m, groups * hpg, 512), dtype=torch.bfloat16))
    pos = _FakeCudaTensor(torch.zeros((m,), dtype=torch.int64))
    cs = _FakeCudaTensor(torch.zeros((16, 64), dtype=torch.float32))

    # Capture BEFORE warming -> falls back to b12x quantizer.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    b12x_bmm_mod.apply_b12x_mxfp8_inv_rope(
        packed, o, pos, cs, heads_per_group=hpg, nope_dim=448, rope_dim=64
    )
    assert used_quantizer == ["b12x"]

    # Eager run warms contig quantizer.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    b12x_bmm_mod.apply_b12x_mxfp8_inv_rope(
        packed, o, pos, cs, heads_per_group=hpg, nope_dim=448, rope_dim=64
    )
    assert used_quantizer == ["b12x", "contig"]

    # Capture AFTER warming -> uses contig quantizer!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    b12x_bmm_mod.apply_b12x_mxfp8_inv_rope(
        packed, o, pos, cs, heads_per_group=hpg, nope_dim=448, rope_dim=64
    )
    assert used_quantizer == ["b12x", "contig", "contig"]

    # Env gate OFF -> falls back to b12x during capture.
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "0")
    b12x_bmm_mod.apply_b12x_mxfp8_inv_rope(
        packed, o, pos, cs, heads_per_group=hpg, nope_dim=448, rope_dim=64
    )
    assert used_quantizer == ["b12x", "contig", "contig", "b12x"]


@pytest.mark.cpu_test
def test_b12x_warmup_unit_warms_4band_swizzled_quant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "1")

    warmed_shapes: list[tuple[int, int, int | None]] = []

    def _fake_swiz(x: torch.Tensor, *, m_pad: int | None = None):
        warmed_shapes.append((int(x.shape[0]), int(x.shape[1]), m_pad))
        return torch.empty((0,)), torch.empty((0,))

    monkeypatch.setattr(act_mod, "quantize_mxfp8_rows_swizzled", _fake_swiz)
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: SimpleNamespace(mm=lambda *a, **kw: torch.empty((0,))),
    )
    monkeypatch.setattr(
        b12x_mod, "current_stream", lambda: SimpleNamespace(cuda_stream=0)
    )

    layer = torch.nn.Module()
    pw = SimpleNamespace(
        in_features=256,
        padded_in_features=384,
        out_features=512,
        weight=SimpleNamespace(values=torch.zeros((512, 384), dtype=torch.uint8)),
    )
    pw_pad = SimpleNamespace(
        in_features=384,
        padded_in_features=384,
        out_features=512,
        weight=pw.weight,
    )
    layer.b12x_mxfp8_packed_weight = pw
    layer.b12x_mxfp8_padded_k_weight = pw_pad

    kernel = b12x_mod.B12xMxfp8LinearKernel.__new__(b12x_mod.B12xMxfp8LinearKernel)
    unit = kernel.get_b12x_warmup_unit(layer, (16, 1024), torch.bfloat16)
    unit.compile()
    assert warmed_shapes == [(128, 256, 128), (128, 384, 128)]
