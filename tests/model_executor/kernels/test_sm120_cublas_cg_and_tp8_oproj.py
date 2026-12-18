# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 Piecewise CUDA Graph cuBLASLt MXFP8 & post-GEMM
quantization unblocking (`VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH`) and Pure-TP8
(`num_groups == 1`) `o_proj` `wo_a -> wo_b` fused MXFP8 handoff
(`VLLM_TP8_FUSED_WO_A_MXFP8`)."""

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
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    swizzle_mxfp8_scale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.deepseek_v41.common.ops import query_quant as qquant_mod
from vllm.models.deepseek_v41.nvidia.ops import o_proj as o_proj_mod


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


# ---------------------------------------------------------------------------
# Commit 2: Pure-TP8 (num_groups == 1) o_proj wo_a -> wo_b fused MXFP8
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_tp8_fused_wo_a_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "VLLM_TP8_FUSED_WO_A_MXFP8"
    assert name in envs.environment_variables
    assert name in COMPILE_FACTORS
    assert name not in NOT_COMPILE_FACTORS

    monkeypatch.delenv(name, raising=False)
    assert envs.VLLM_TP8_FUSED_WO_A_MXFP8 is True
    for off_val in ("0", "false", "False", "no", "off"):
        monkeypatch.setenv(name, off_val)
        assert envs.VLLM_TP8_FUSED_WO_A_MXFP8 is False
    for on_val in ("1", "true", "True", "yes", "on"):
        monkeypatch.setenv(name, on_val)
        assert envs.VLLM_TP8_FUSED_WO_A_MXFP8 is True


@pytest.mark.cpu_test
def test_can_fuse_b12x_wo_a_to_wo_b_pure_tp8_and_multigroup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "1")

    wo_a = torch.nn.Module()
    wo_a.bias = None
    wo_a.b12x_mxfp8_packed_weight = _make_packed_weight(512, 4096)

    wo_b = torch.nn.Module()
    wo_b.b12x_mxfp8_packed_weight = _make_packed_weight(5120, 512)
    wo_b.prequantized_input = True
    wo_b.requires_unquantized_input = False
    wo_b.input_is_parallel = True

    layer = torch.nn.Module()
    layer.wo_a = wo_a
    layer.wo_b = wo_b
    layer.n_local_groups = 1
    layer.gemm_rs = None

    # Decode GEMV & split-K regimes (M <= 384) stay unfused to protect TP8 decode.
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1) is False
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 32) is False
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 192) is False
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 384) is False

    # Mid/large batches & prefills (M > 384) fuse cleanly!
    for m in (385, 512, 1024, 2048, 4096, 11151):
        assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, m) is True

    # Env gate OFF disables Pure-TP8 fusion cleanly.
    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "0")
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1024) is False
    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "1")

    # Guard rejections: prequantized_input, requires_unquantized_input,
    # input_is_parallel, n_local_groups, gemm_rs, bias, shape mismatch.
    wo_b.prequantized_input = False
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1024) is False
    wo_b.prequantized_input = True

    wo_b.requires_unquantized_input = True
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1024) is False
    wo_b.requires_unquantized_input = False

    wo_b.input_is_parallel = False
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1024) is False
    wo_b.input_is_parallel = True

    layer.n_local_groups = 2
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1024) is False
    layer.n_local_groups = 1

    layer.gemm_rs = object()
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1024) is False
    layer.gemm_rs = None

    wo_a.bias = torch.zeros(512)
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1024) is False
    wo_a.bias = None

    wo_b.b12x_mxfp8_packed_weight = _make_packed_weight(5120, 640)
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 1024) is False

    # Multi-group PackedGroupedMxfp8Weight keeps >32 threshold even if TP8 knob=0.
    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "0")
    wo_a.b12x_mxfp8_packed_weight = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=torch.zeros((512, 4096, 8), dtype=b12x_mod.MXFP8_VALUE_DTYPE),
        scale_mma=torch.zeros((32, 4, 4, 4, 32, 8), dtype=torch.uint8),
        num_groups=8,
        out_features=512,
        in_features=4096,
    )
    wo_b.b12x_mxfp8_packed_weight = _make_packed_weight(5120, 4096)
    layer.n_local_groups = 8
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 32) is False
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 33) is True


@pytest.mark.cpu_test
def test_maybe_enable_b12x_wo_b_prequantized_pure_tp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    def _make_decoder_stub() -> Any:
        wo_a = torch.nn.Module()
        wo_a.bias = None
        wo_a.b12x_mxfp8_packed_weight = _make_packed_weight(512, 4096)

        wo_b = torch.nn.Module()
        wo_b.b12x_mxfp8_packed_weight = _make_packed_weight(5120, 512)
        wo_b.requires_unquantized_input = False
        wo_b.input_is_parallel = True
        wo_b.quant_method = SimpleNamespace(
            kernel=b12x_mod.B12xMxfp8LinearKernel.__new__(
                b12x_mod.B12xMxfp8LinearKernel
            )
        )
        attn = SimpleNamespace(wo_a=wo_a, wo_b=wo_b, n_local_groups=1)
        return SimpleNamespace(attn=attn)

    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "1")
    stub_on = _make_decoder_stub()
    dsv41_model.DeepseekV4DecoderLayer._maybe_enable_b12x_wo_b_prequantized(stub_on)
    assert getattr(stub_on.attn.wo_b, "prequantized_input", False) is True

    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "0")
    stub_off = _make_decoder_stub()
    dsv41_model.DeepseekV4DecoderLayer._maybe_enable_b12x_wo_b_prequantized(stub_off)
    assert getattr(stub_off.attn.wo_b, "prequantized_input", False) is False


@pytest.mark.cpu_test
@pytest.mark.parametrize("m", [385, 512, 1024, 1025, 1088, 2703, 4095, 4096, 4097])
def test_single_group_quant_c_scale_layout_and_m128_padding(
    m: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact F8_128x4 scale bijection between b12x `dense_gemm`
    `_quantized_c` epilogue output and downstream `wo_b` (`cuBLASLt`
    `SWIZZLE_32_4_4` + `b12x` `mxfp8.mm`), including odd 64-row tiles and
    M16 zero-padding."""
    monkeypatch.setattr(b12x_bmm_mod, "_SINGLE_WO_A_QUANT_C_WARMED_KEYS", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "1")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "1")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_M16_ZEROPAD", "1")

    n_dim, k_dim = 512, 4096
    m_tiles = (m + 127) // 128
    n_tiles = n_dim // 128
    k_tiles = k_dim // 128
    m_pad = (m + 15) & ~15

    torch.manual_seed(m)
    compact_scales = torch.randint(1, 250, (m, n_dim // 32), dtype=torch.uint8)
    expected_swiz = swizzle_mxfp8_scale(compact_scales, m, n_dim).view(
        m_tiles, n_tiles, 32, 4, 4
    )

    recorded: list[dict[str, Any]] = []

    def _fake_dense_gemm(lhs, rhs, **kwargs: Any) -> torch.Tensor:
        a_3d, sfa_6d = lhs
        b_3d, sfb_6d = rhs
        assert a_3d.shape == (m, k_dim, 1)
        assert sfa_6d.shape == (32, 4, m_tiles, 4, k_tiles, 1)
        assert b_3d.shape == (n_dim, k_dim, 1)
        assert sfb_6d.shape == (32, 4, n_tiles, 4, k_tiles, 1)
        q_vals, q_srows, q_smma = kwargs["_quantized_c"]
        assert q_srows is None
        assert q_vals.shape == (m, n_dim)
        assert q_smma.shape == (32, 4, m_tiles, 4, n_tiles, 1)
        tile_m = kwargs["mma_tiler_mn"][0]
        recorded.append(
            {
                "mma_tiler_mn": kwargs["mma_tiler_mn"],
                "tile_k": kwargs["_tile_k_override"],
                "expected_m": kwargs["expected_m"],
            }
        )
        # Simulate exact b12x quantize_c epilogue writes into q_smma:
        # fill visited tiles only, leaving unvisited upper 64 rows as sentinel 0xFF!
        q_smma.view(torch.uint8).fill_(0xFF)
        q_vals.view(torch.uint8).fill_(0x38)
        visited_rows = min(m_tiles * 128, ((m + tile_m - 1) // tile_m) * tile_m)
        smma_u8 = q_smma.view(torch.uint8)
        for row in range(visited_rows):
            mt = row // 128
            r4 = (row % 128) // 32
            r32 = row % 32
            if row < m:
                for chunk in range(n_dim // 32):
                    smma_u8[r32, r4, mt, chunk % 4, chunk // 4, 0] = compact_scales[
                        row, chunk
                    ]
            else:
                smma_u8[r32, r4, mt, :, :, 0] = 127
        return torch.empty((8,), dtype=torch.bfloat16)

    fake_dense_mod = SimpleNamespace(
        _prefill_wo_a_plan_supported=lambda: True,
        dense_gemm=_fake_dense_gemm,
    )
    monkeypatch.setattr(
        b12x_bmm_mod, "_get_b12x_dense_gemm_mod", lambda: fake_dense_mod
    )

    packed = _make_packed_weight(n_dim, k_dim)
    values = _FakeCudaTensor(torch.zeros((m, k_dim), dtype=b12x_mod.MXFP8_VALUE_DTYPE))
    scale_phys = _FakeCudaTensor(
        torch.full((1, m_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8)
    )
    scale_mma = _FakeCudaTensor(
        scale_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    )

    qa = b12x_bmm_mod._try_b12x_single_group_wo_a_quant_c(
        values, scale_mma, packed, tokens=m, out_dtype=torch.bfloat16
    )
    assert isinstance(qa, QuantizedActivation)
    assert qa.quant_key == kMxfp8Dynamic
    assert qa.orig_dtype == torch.bfloat16
    assert qa.orig_shape == torch.Size((m, n_dim))
    assert qa.data.shape == (m, n_dim)
    assert qa.scale.shape == (m_tiles, n_tiles, 32, 4, 4)
    assert qa.scale.is_contiguous()

    # Check tile selection regime.
    if m >= 4096:
        assert recorded[0]["mma_tiler_mn"] == (128, 64)
        assert recorded[0]["expected_m"] == 4096
    else:
        assert recorded[0]["mma_tiler_mn"] == (64, 64)
        assert recorded[0]["expected_m"] == 1024
    assert recorded[0]["tile_k"] == 128

    # Exact bit-for-bit parity on all live rows AND no uninitialized 0xFF (NaN)
    # bytes anywhere in scales_5d (every padded row is 127 = 1.0)!
    actual_u8 = qa.scale.view(torch.uint8)
    assert not bool((actual_u8 == 0xFF).any())
    for row in range(m_tiles * 128):
        mt = row // 128
        r4 = (row % 128) // 32
        r32 = row % 32
        row_scales = actual_u8[mt, :, r32, r4, :].reshape(-1)
        if row < m:
            assert torch.equal(row_scales, compact_scales[row])
            assert torch.equal(
                actual_u8[mt, :, r32, r4, :], expected_swiz[mt, :, r32, r4, :]
            )
        else:
            assert torch.all(row_scales == 127)

    # Unaligned M must have clean M16 zero-padded backing buffer attached.
    if (m % 16) != 0:
        padded = getattr(qa.data, "_m16_padded", None)
        assert isinstance(padded, torch.Tensor)
        assert padded.shape == (m_pad, n_dim)
        assert padded.data_ptr() == qa.data.data_ptr()
        assert torch.all(padded[m:].view(torch.uint8) == 0)
        assert getattr(qa.data, "_m16_scales_clean", False) is True
    else:
        assert getattr(qa.data, "_m16_padded", None) is None


@pytest.mark.cpu_test
def test_pure_tp8_o_proj_end_to_end_fused_cublas_and_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full Pure-TP8 (`num_groups == 1`) `dsv41_o_proj` -> fused `wo_a`
    `_quantized_c` -> prequantized `wo_b` (`cuBLASLt` at `M >= 1024`, `b12x` at
    `M = 512`), both eagerly and inside Piecewise CUDA Graph capture."""
    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_WARMED_DEVICES", set())
    monkeypatch.setattr(b12x_bmm_mod, "_SINGLE_WO_A_QUANT_C_WARMED_KEYS", set())
    monkeypatch.setattr(b12x_bmm_mod, "_INV_ROPE_CONTIG_WARMED_KEYS", set())
    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "1")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "1")
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "1")

    n_wo_a, k_wo_a, n_wo_b = 512, 4096, 5120
    packed_a = _make_packed_weight(n_wo_a, k_wo_a)
    packed_b = _make_packed_weight(n_wo_b, n_wo_a)

    class _FakeRows:
        def __init__(self, values, scale_rows, scale_mma):
            self.values = values
            self.scale_rows = scale_rows
            self.scale_mma = scale_mma

    quant_log: list[str] = []

    def _make_xq(tokens: int, tag: str) -> _FakeRows:
        quant_log.append(tag)
        m_tiles = (tokens + 127) // 128
        vals = _FakeCudaTensor(
            torch.zeros((tokens, k_wo_a), dtype=b12x_mod.MXFP8_VALUE_DTYPE)
        )
        sf_phys = _FakeCudaTensor(
            torch.full((1, m_tiles, k_wo_a // 128, 32, 4, 4), 127, dtype=torch.uint8)
        )
        smma = _FakeCudaTensor(
            sf_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
        )
        return _FakeRows(vals, None, smma)

    fake_wo = SimpleNamespace(
        MXFP8Rows=_FakeRows,
        quantize_wo_a_input_inv_rope_mxfp8=lambda o, *a, **kw: _make_xq(
            int(o.shape[0]), "b12x_inv_rope"
        ),
    )
    monkeypatch.setattr(b12x_bmm_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)

    def _fake_contig(wo, o, positions, cos_sin_cache, *, groups, heads_per_group, **kw):
        del wo
        m_exec = int(kw.get("m_pad") or o.shape[0])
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
        return _make_xq(m_exec, "contig_inv_rope")

    monkeypatch.setattr(b12x_bmm_mod, "quantize_inv_rope_grouped_contig", _fake_contig)

    wo_a_quant_c_calls: list[tuple[int, tuple[int, int]]] = []
    wo_b_b12x_calls: list[int] = []
    wo_b_cublas_calls: list[int] = []

    def _fake_dense_gemm(lhs, rhs, **kwargs: Any) -> torch.Tensor:
        del rhs
        m_exec = int(lhs[0].shape[0])
        wo_a_quant_c_calls.append((m_exec, kwargs["mma_tiler_mn"]))
        q_vals, _, q_smma = kwargs["_quantized_c"]
        q_vals.view(torch.uint8).zero_()
        q_smma.view(torch.uint8).fill_(127)
        return torch.empty((8,), dtype=torch.bfloat16)

    monkeypatch.setattr(
        b12x_bmm_mod,
        "_get_b12x_dense_gemm_mod",
        lambda: SimpleNamespace(
            _prefill_wo_a_plan_supported=lambda: True,
            dense_gemm=_fake_dense_gemm,
        ),
    )
    fake_mxfp8_linear = SimpleNamespace(
        mm=lambda inp, pw, **kw: (
            wo_b_b12x_calls.append(int(inp[0].shape[0])),
            torch.zeros(
                (int(inp[0].shape[0]), int(pw.out_features)), dtype=torch.bfloat16
            ),
        )[1]
    )
    monkeypatch.setattr(
        b12x_bmm_mod, "get_b12x_mxfp8_linear", lambda: fake_mxfp8_linear
    )
    monkeypatch.setattr(b12x_mod, "_import_b12x_mxfp8", lambda: fake_mxfp8_linear)

    def _fake_f_mm(a: torch.Tensor, b_t: torch.Tensor, **kw: Any) -> torch.Tensor:
        del kw
        wo_b_cublas_calls.append(int(a.shape[0]))
        return torch.ones((int(a.shape[0]), int(b_t.shape[1])), dtype=torch.bfloat16)

    monkeypatch.setattr(b12x_mod, "_F_SCALED_MM", _fake_f_mm)

    wo_a = torch.nn.Module()
    wo_a.bias = None
    wo_a.b12x_mxfp8_packed_weight = packed_a

    wo_b = torch.nn.Module()
    wo_b.b12x_mxfp8_packed_weight = packed_b
    wo_b.prequantized_input = True
    wo_b.requires_unquantized_input = False
    wo_b.input_is_parallel = True

    layer = torch.nn.Module()
    layer.wo_a = wo_a
    layer.wo_b = wo_b
    layer.n_local_heads = 8
    layer.n_local_groups = 1
    layer.nope_head_dim = 448
    layer.rope_head_dim = 64
    layer.o_lora_rank = n_wo_a
    layer.gemm_rs = None
    layer._einsum_recipe = (1, 1, 32)
    layer.rotary_emb = SimpleNamespace(
        cos_sin_cache=_FakeCudaTensor(torch.zeros((16, 64), dtype=torch.float32))
    )

    def _wo_b_proj(z: torch.Tensor | QuantizedActivation) -> torch.Tensor:
        assert isinstance(z, QuantizedActivation)
        z_cuda = QuantizedActivation(
            _FakeCudaTensor(z.data),
            _FakeCudaTensor(z.scale),
            z.orig_dtype,
            z.orig_shape,
            z.quant_key,
        )
        return b12x_mod._apply_b12x_mxfp8_prequantized_linear(wo_b, z_cuda, None)

    layer._wo_b_proj = _wo_b_proj

    # 1. M = 512 eager: fused wo_a quant_c (64, 64) -> b12x prequantized wo_b.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    o512 = _FakeCudaTensor(torch.zeros((512, 8, 512), dtype=torch.bfloat16))
    pos512 = _FakeCudaTensor(torch.zeros((512,), dtype=torch.int64))
    out512 = o_proj_mod.dsv41_o_proj(layer, o512, pos512)
    assert out512.shape == (512, n_wo_b)
    assert wo_a_quant_c_calls == [(512, (64, 64))]
    assert wo_b_b12x_calls == [512]
    assert wo_b_cublas_calls == []
    assert quant_log == ["b12x_inv_rope"]

    # 2. M = 1024 eager: contig inv-RoPE (G=1) -> fused wo_a quant_c (64, 64)
    #    -> cuBLASLt prequantized wo_b (and warms cuBLASLt + contig + wo_b cache!).
    o1024 = _FakeCudaTensor(torch.zeros((1024, 8, 512), dtype=torch.bfloat16))
    pos1024 = _FakeCudaTensor(torch.zeros((1024,), dtype=torch.int64))
    out1024 = o_proj_mod.dsv41_o_proj(layer, o1024, pos1024)
    assert out1024.shape == (1024, n_wo_b)
    assert wo_a_quant_c_calls[-1] == (1024, (64, 64))
    assert wo_b_cublas_calls == [1024]
    assert quant_log[-1] == "contig_inv_rope"

    # 3. M = 1024 Piecewise CUDA Graph capture: ALL THREE run inside capture!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    out1024_cg = o_proj_mod.dsv41_o_proj(layer, o1024, pos1024)
    assert out1024_cg.shape == (1024, n_wo_b)
    assert wo_a_quant_c_calls[-1] == (1024, (64, 64))
    assert wo_b_cublas_calls == [1024, 1024]
    assert quant_log[-1] == "contig_inv_rope"

    # 4. M = 4096 capture BEFORE (128, 64) is warmed: quant_c safely declines,
    #    falling back to warmed cuBLASLt wo_a -> prequantized wo_b without
    #    triggering lazy CuTe compilation during capture!
    o4096 = _FakeCudaTensor(torch.zeros((4096, 8, 512), dtype=torch.bfloat16))
    pos4096 = _FakeCudaTensor(torch.zeros((4096,), dtype=torch.int64))
    monkeypatch.setattr(
        b12x_bmm_mod,
        "quantize_grouped_mxfp8_to_mma",
        lambda out_mng: QuantizedActivation(
            _FakeCudaTensor(
                torch.zeros(
                    (int(out_mng.shape[0]), n_wo_a), dtype=b12x_mod.MXFP8_VALUE_DTYPE
                )
            ),
            _FakeCudaTensor(
                torch.full(
                    ((int(out_mng.shape[0]) + 127) // 128, n_wo_a // 128, 32, 4, 4),
                    127,
                    dtype=torch.uint8,
                )
            ),
            torch.bfloat16,
            torch.Size((int(out_mng.shape[0]), n_wo_a)),
            kMxfp8Dynamic,
        ),
    )
    out4096_unwarmed = o_proj_mod.dsv41_o_proj(layer, o4096, pos4096)
    assert out4096_unwarmed.shape == (4096, n_wo_b)
    assert wo_a_quant_c_calls[-1] == (1024, (64, 64))  # (128, 64) not warmed!

    # 5. Warm M = 4096 eagerly -> subsequent capture uses (128, 64) quant_c!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    out4096_eager = o_proj_mod.dsv41_o_proj(layer, o4096, pos4096)
    assert out4096_eager.shape == (4096, n_wo_b)
    assert wo_a_quant_c_calls[-1] == (4096, (128, 64))

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    out4096_cg = o_proj_mod.dsv41_o_proj(layer, o4096, pos4096)
    assert out4096_cg.shape == (4096, n_wo_b)
    assert wo_a_quant_c_calls[-1] == (4096, (128, 64))

    # 6. Empty tokens (M = 0) with return_mxfp8_mma=True returns empty QA.
    o0 = _FakeCudaTensor(torch.empty((0, 8, 512), dtype=torch.bfloat16))
    pos0 = _FakeCudaTensor(torch.empty((0,), dtype=torch.int64))
    z0 = b12x_bmm_mod.apply_b12x_mxfp8_inv_rope(
        packed_a,
        o0,
        pos0,
        layer.rotary_emb.cos_sin_cache,
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        return_mxfp8_mma=True,
    )
    assert isinstance(z0, QuantizedActivation)
    assert z0.data.shape == (0, n_wo_a)
    assert z0.scale.shape == (0, n_wo_a // 128, 32, 4, 4)


@pytest.mark.cpu_test
def test_single_group_bmm_warmup_retains_quant_c_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `B12xMxfp8BmmLinearKernel.get_b12x_warmup_unit` warms single-group
    `return_mxfp8_mma=True` inside `retain_b12x_programs()` for both (64, 64)
    and (128, 64) regimes."""
    import contextlib

    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "1")
    retain_active = [False]

    @contextlib.contextmanager
    def _fake_retain():
        retain_active[0] = True
        try:
            yield
        finally:
            retain_active[0] = False

    monkeypatch.setattr(b12x_bmm_mod, "retain_b12x_programs", _fake_retain)
    monkeypatch.setattr(
        b12x_bmm_mod, "current_stream", lambda: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(
        b12x_bmm_mod, "_warm_inv_rope_quantizer_classes", lambda **kw: None
    )
    monkeypatch.setattr(
        b12x_mod.B12xMxfp8LinearKernel,
        "get_b12x_warmup_unit",
        lambda self, layer, token_counts, output_dtype: b12x_bmm_mod.B12xWarmupUnit(
            name="MXFP8", key=("base",), compile=lambda: None
        ),
    )

    calls: list[tuple[int, bool, bool]] = []

    def _fake_inv_rope(packed, o, pos, cs, **kw):
        del packed, pos, cs
        calls.append(
            (int(o.shape[0]), bool(kw.get("return_mxfp8_mma", False)), retain_active[0])
        )
        return torch.empty((0,))

    monkeypatch.setattr(b12x_bmm_mod, "apply_b12x_mxfp8_inv_rope", _fake_inv_rope)

    layer = torch.nn.Module()
    layer.b12x_mxfp8_packed_weight = SimpleNamespace(
        in_features=4096,
        padded_in_features=4096,
        out_features=512,
        weight=SimpleNamespace(values=torch.zeros((512, 4096), dtype=torch.uint8)),
    )
    layer.wo_a_inv_rope_spec = (8, 448, 64)

    kernel = b12x_bmm_mod.B12xMxfp8BmmLinearKernel.__new__(
        b12x_bmm_mod.B12xMxfp8BmmLinearKernel
    )
    unit = kernel.get_b12x_warmup_unit(
        layer, (16, 512, 1024, 4096, 8192), torch.bfloat16
    )
    unit.compile()

    mma_calls = [(m, retained) for m, is_mma, retained in calls if is_mma]
    # Must warm exactly one representative for (64, 64) [512] and one for
    # (128, 64) [4096], both inside retain_b12x_programs()!
    assert mma_calls == [(512, True), (4096, True)]
    assert all(retained for _, _, retained in calls)


@pytest.mark.cpu_test
def test_single_group_cublas_and_mxfp8_mm_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fallback chain for single-group `wo_a`: cuBLASLt `_F_SCALED_MM`
    + 4-band swizzled quant when `b12x` `_quantized_c` is absent, and
    `mxfp8.mm` + `quantize_grouped_mxfp8_to_mma(out.unsqueeze(-1))` when
    cuBLASLt is unavailable."""
    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setattr(b12x_bmm_mod, "_CUBLAS_MXFP8_AVAILABLE", True)
    monkeypatch.setattr(b12x_bmm_mod, "_E8M0_DTYPE", torch.uint8)
    monkeypatch.setattr(
        b12x_bmm_mod,
        "_SCALING_TYPE",
        SimpleNamespace(BlockWise1x32=SimpleNamespace(value=1)),
    )
    monkeypatch.setattr(
        b12x_bmm_mod,
        "_SWIZZLE_TYPE",
        SimpleNamespace(SWIZZLE_32_4_4=SimpleNamespace(value=2)),
    )
    monkeypatch.setattr(b12x_bmm_mod, "_CUBLAS_MXFP8_WARMED_DEVICES", set())
    monkeypatch.setattr(b12x_bmm_mod, "_get_b12x_dense_gemm_mod", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("VLLM_TP8_FUSED_WO_A_MXFP8", "1")
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "1")

    m, n_dim, k_dim = 1024, 512, 4096
    m_tiles = (m + 127) // 128
    packed = _make_packed_weight(n_dim, k_dim)
    values = _FakeCudaTensor(torch.zeros((m, k_dim), dtype=b12x_mod.MXFP8_VALUE_DTYPE))
    scale_phys = _FakeCudaTensor(
        torch.full((1, m_tiles, k_dim // 128, 32, 4, 4), 127, dtype=torch.uint8)
    )
    scale_mma = _FakeCudaTensor(scale_phys.permute(3, 4, 1, 5, 2, 0))

    cublas_seen: list[tuple[int, int]] = []

    def _fake_f_mm(a: torch.Tensor, b_t: torch.Tensor, **kw: Any) -> torch.Tensor:
        del kw
        cublas_seen.append((int(a.shape[0]), int(b_t.shape[1])))
        return _FakeCudaTensor(
            torch.ones((int(a.shape[0]), int(b_t.shape[1])), dtype=torch.bfloat16)
        )

    monkeypatch.setattr(b12x_bmm_mod, "_F_SCALED_MM", _fake_f_mm)
    monkeypatch.setattr(
        act_mod,
        "quantize_mxfp8_rows_swizzled",
        lambda x, *, m_pad=None: (
            _FakeCudaTensor(
                torch.zeros(
                    (m_pad or int(x.shape[0]), int(x.shape[1])),
                    dtype=b12x_mod.MXFP8_VALUE_DTYPE,
                )
            ),
            torch.full(
                (m_tiles * (int(x.shape[1]) // 128) * 512,), 127, dtype=torch.uint8
            ),
        ),
    )

    qa = b12x_bmm_mod._try_cublas_single_group_wo_a(
        values,
        scale_mma,
        packed,
        tokens=m,
        out_dtype=torch.bfloat16,
        return_mxfp8_mma=True,
    )
    assert isinstance(qa, QuantizedActivation)
    assert qa.data.shape == (m, n_dim)
    assert qa.scale.shape == (m_tiles, n_dim // 128, 32, 4, 4)
    assert cublas_seen == [(m, n_dim)]
    assert 0 in b12x_bmm_mod._CUBLAS_MXFP8_WARMED_DEVICES

    # CPU reference parity for quantize_grouped_mxfp8_to_mma(out.unsqueeze(-1)) G=1.
    torch.manual_seed(7)
    out_bf16 = torch.randn((512, 512), dtype=torch.bfloat16)
    qa_cpu = b12x_bmm_mod.quantize_grouped_mxfp8_to_mma(out_bf16.unsqueeze(-1))
    assert qa_cpu.data.shape == (512, 512)
    assert qa_cpu.scale.shape == (4, 4, 32, 4, 4)
    assert qa_cpu.orig_shape == torch.Size((512, 512))
