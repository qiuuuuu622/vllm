# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 Opt14-C (unaligned M cuBLASLt MXFP8) and
D12-1A/1B (Engram FULL CG GreenCtx aux stream + wkv || C1 overlap)."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod
from vllm.model_executor.kernels.linear.mxfp8 import b12x_bmm as b12x_bmm_mod
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_rdma as rdma_mod,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.deepseek_v41 import attention as attn_mod
from vllm.models.deepseek_v41.common import engram as engram_mod
from vllm.models.deepseek_v41.nvidia import model as dsv41_model
from vllm.utils import cuda_green_ctx as green_ctx_mod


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


@pytest.mark.cpu_test
def test_and_envs_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "VLLM_MXFP8_CUBLAS_UNALIGNED_M",
        "VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM",
        "VLLM_DSV41_ENGRAM_CG_WKV_OVERLAP",
    ):
        assert name in envs.environment_variables
        assert name in COMPILE_FACTORS
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) is True
        monkeypatch.setenv(name, "0")
        assert getattr(envs, name) is False
        monkeypatch.setenv(name, "1")
        assert getattr(envs, name) is True


@pytest.mark.cpu_test
def test_cublas_mxfp8_packed_and_prequantized_unaligned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    k, n = 128, 128
    m_unaligned = 4101
    m_pad = (m_unaligned + 15) & ~15
    assert m_pad == 4112

    layer = torch.nn.Module()
    pw = SimpleNamespace(out_features=n, in_features=k, padded_in_features=k)
    w_val = _FakeCudaTensor(torch.ones((n, k), dtype=torch.uint8))
    w_sf = _FakeCudaTensor(torch.ones((n * k // 32,), dtype=torch.uint8))
    setattr(layer, "b12x_mxfp8_packed_weight", pw)
    setattr(layer, "_cublas_mxfp8_weight_cache", (id(pw), w_val, w_sf))

    # Opt14-C toggle controls unaligned M acceptance in _get_cublas_mxfp8_weight_views.
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "0")
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, pw, m_unaligned, k, torch.bfloat16, None
        )
        is None
    )
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "1")
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, pw, m_unaligned, k, torch.bfloat16, None
        )
        is not None
    )

    # 1. _try_cublas_mxfp8_packed: allocates m_pad rows, zeros [m:], slices [:m].
    quant_calls: list[tuple[int, int]] = []
    mm_shapes: list[tuple[int, int]] = []

    def _empty_rows(rows: int, cols: int, device: torch.device) -> Any:
        vals = torch.full((rows, cols), 7, dtype=torch.uint8, device=device)
        scale_rows = torch.zeros((rows, cols // 32), dtype=torch.uint8, device=device)
        m_tiles = (rows + 127) // 128
        # Build contiguous [1, m_tiles, k_tiles, 32, 4, 4] then permute to 6D.
        base = torch.zeros(
            (1, m_tiles, cols // 128, 32, 4, 4), dtype=torch.uint8, device=device
        )
        scale_mma = base.permute(3, 4, 1, 5, 2, 0)
        return SimpleNamespace(values=vals, scale_rows=scale_rows, scale_mma=scale_mma)

    def _quant_rows(
        inp: torch.Tensor,
        vals: torch.Tensor,
        scale_rows: torch.Tensor,
        scale_mma: torch.Tensor,
        *,
        expected_m: int,
    ) -> None:
        del scale_rows, scale_mma
        quant_calls.append((int(inp.shape[0]), expected_m))
        vals[: int(inp.shape[0])].fill_(3)

    def _fake_scaled_mm(
        a: torch.Tensor, b_t: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        del kwargs
        mm_shapes.append((int(a.shape[0]), int(b_t.shape[1])))
        # Padding rows must have been zeroed before GEMM.
        assert torch.all(a[m_unaligned:] == 0)
        return torch.full(
            (int(a.shape[0]), int(b_t.shape[1])), 5.0, dtype=torch.bfloat16
        )

    monkeypatch.setattr(
        b12x_mod, "_get_b12x_row_quantizers", lambda: (_empty_rows, _quant_rows)
    )
    monkeypatch.setattr(b12x_mod, "_F_SCALED_MM", _fake_scaled_mm)

    inp = _FakeCudaTensor(torch.ones((m_unaligned, k), dtype=torch.bfloat16))
    out = b12x_mod._try_cublas_mxfp8_packed(layer, inp, pw, None)
    assert out is not None
    assert out.shape == (m_unaligned, n)
    assert torch.all(out == 5.0)
    assert quant_calls == [(m_unaligned, m_unaligned)]
    assert mm_shapes == [(m_pad, n)]

    # 2. _try_cublas_mxfp8_prequantized: 128-row tile split (head=4096, tail=5->16).
    out_calls: list[int] = []
    tail_calls: list[int] = []

    def _fake_scaled_mm_v2_out(
        a: torch.Tensor, b_t: torch.Tensor, *args: Any, out: torch.Tensor
    ) -> None:
        del b_t, args
        out_calls.append(int(a.shape[0]))
        out.fill_(2.0)

    def _fake_tail_scaled_mm(
        a: torch.Tensor, b_t: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        del kwargs
        tail_calls.append(int(a.shape[0]))
        assert torch.all(a[5:].view(torch.uint8) == 0)
        return torch.full(
            (int(a.shape[0]), int(b_t.shape[1])), 4.0, dtype=torch.bfloat16
        )

    monkeypatch.setattr(b12x_mod, "_ATEN_SCALED_MM_V2_OUT", _fake_scaled_mm_v2_out)
    monkeypatch.setattr(b12x_mod, "_F_SCALED_MM", _fake_tail_scaled_mm)

    m_tiles = (m_unaligned + 127) // 128
    qa_data = _FakeCudaTensor(
        torch.full((m_unaligned, k), 1, dtype=torch.uint8).view(
            b12x_mod.MXFP8_VALUE_DTYPE
        )
    )
    qa_scale = _FakeCudaTensor(
        torch.ones((m_tiles, k // 128, 32, 4, 4), dtype=torch.uint8)
    )
    qa = QuantizedActivation(
        data=qa_data,
        scale=qa_scale,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((m_unaligned, k)),
        quant_key=kMxfp8Dynamic,
    )
    preq_out = b12x_mod._try_cublas_mxfp8_prequantized(layer, qa, None)
    assert preq_out is not None
    assert preq_out.shape == (m_unaligned, n)
    assert out_calls == [4096]
    assert tail_calls == [16]
    assert torch.all(preq_out[:4096] == 2.0)
    assert torch.all(preq_out[4096:] == 4.0)


@pytest.mark.cpu_test
def test_apply_cublas_mxfp8_packed_linear_out_unaligned_and_capture_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_WARMED_DEVICES", set())

    k, n = 128, 128
    layer = torch.nn.Module()
    pw = SimpleNamespace(out_features=n, in_features=k, padded_in_features=k)
    w_val = _FakeCudaTensor(torch.ones((n, k), dtype=torch.uint8))
    w_sf = _FakeCudaTensor(torch.ones((n * k // 32,), dtype=torch.uint8))
    setattr(layer, "b12x_mxfp8_packed_weight", pw)
    setattr(layer, "_cublas_mxfp8_weight_cache", (id(pw), w_val, w_sf))

    def _empty_rows(rows: int, cols: int, device: torch.device) -> Any:
        vals = torch.full((rows, cols), 9, dtype=torch.uint8, device=device)
        scale_rows = torch.zeros((rows, cols // 32), dtype=torch.uint8, device=device)
        m_tiles = (rows + 127) // 128
        base = torch.zeros(
            (1, m_tiles, cols // 128, 32, 4, 4), dtype=torch.uint8, device=device
        )
        return SimpleNamespace(
            values=vals, scale_rows=scale_rows, scale_mma=base.permute(3, 4, 1, 5, 2, 0)
        )

    def _quant_rows(
        inp: torch.Tensor,
        vals: torch.Tensor,
        scale_rows: torch.Tensor,
        scale_mma: torch.Tensor,
        *,
        expected_m: int,
    ) -> None:
        del scale_rows, scale_mma, expected_m
        vals[: int(inp.shape[0])].fill_(1)

    head_rows: list[int] = []
    tail_rows: list[int] = []

    def _fake_v2_out(
        a: torch.Tensor, b_t: torch.Tensor, *args: Any, out: torch.Tensor
    ) -> None:
        del b_t, args
        head_rows.append(int(a.shape[0]))
        out.fill_(2.0)

    def _fake_f_mm(a: torch.Tensor, b_t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        tail_rows.append(int(a.shape[0]))
        return torch.full(
            (int(a.shape[0]), int(b_t.shape[1])), 6.0, dtype=torch.bfloat16
        )

    monkeypatch.setattr(
        b12x_mod, "_get_b12x_row_quantizers", lambda: (_empty_rows, _quant_rows)
    )
    monkeypatch.setattr(b12x_mod, "_ATEN_SCALED_MM_V2_OUT", _fake_v2_out)
    monkeypatch.setattr(b12x_mod, "_F_SCALED_MM", _fake_f_mm)

    x37 = _FakeCudaTensor(torch.ones((37, k), dtype=torch.bfloat16))
    out37 = _FakeCudaTensor(torch.empty((37, n), dtype=torch.bfloat16))

    # Reject unaligned M when VLLM_MXFP8_CUBLAS_UNALIGNED_M=0.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "0")
    assert b12x_mod.apply_cublas_mxfp8_packed_linear_out(layer, x37, out37) is False

    # Capture guard: rejected before eager warmup even with allow_capture=True.
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x32 = _FakeCudaTensor(torch.ones((32, k), dtype=torch.bfloat16))
    out32 = _FakeCudaTensor(torch.empty((32, n), dtype=torch.bfloat16))
    assert (
        b12x_mod.apply_cublas_mxfp8_packed_linear_out(
            layer, x32, out32, allow_capture=False
        )
        is False
    )
    assert (
        b12x_mod.apply_cublas_mxfp8_packed_linear_out(
            layer, x32, out32, allow_capture=True
        )
        is False
    )

    # Eager unaligned M=37 succeeds (head=32 + tail=5->16) and warms device 0.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert b12x_mod.apply_cublas_mxfp8_packed_linear_out(layer, x37, out37) is True
    assert head_rows == [32] and tail_rows == [16]
    assert torch.all(out37[:32] == 2.0) and torch.all(out37[32:] == 6.0)
    assert 0 in b12x_mod._CUBLAS_MXFP8_WARMED_DEVICES

    # Once warmed, capture succeeds with allow_capture=True and rejects False.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert (
        b12x_mod.apply_cublas_mxfp8_packed_linear_out(
            layer, x32, out32, allow_capture=False
        )
        is False
    )
    assert (
        b12x_mod.apply_cublas_mxfp8_packed_linear_out(
            layer, x32, out32, allow_capture=True
        )
        is True
    )


@pytest.mark.cpu_test
def test_b12x_bmm_unaligned_and_split_wq_b_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    monkeypatch.setattr(b12x_bmm_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(b12x_bmm_mod, "dbo_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

    class _FakeStream:
        cuda_stream = 77

        def wait_stream(self, _other: object) -> None:
            pass

    fake_cur = _FakeStream()
    fake_aux = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: fake_cur)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setitem(b12x_bmm_mod._CUBLAS_BMM_AUX_STREAMS, 0, cast(Any, fake_aux))

    bmm_calls: list[int] = []

    def _fake_v2_out(
        a: torch.Tensor, b_t: torch.Tensor, *args: Any, out: torch.Tensor
    ) -> None:
        del b_t, args
        bmm_calls.append(int(a.shape[0]))
        out.fill_(1.5 if int(a.shape[0]) == 4096 else 2.5)

    monkeypatch.setattr(b12x_bmm_mod, "_ATEN_SCALED_MM_V2_OUT", _fake_v2_out)

    tokens, k_dim, n_dim, g_count = 4101, 128, 128, 2
    m_tiles = (tokens + 127) // 128
    n_tiles = (n_dim + 127) // 128
    k_tiles = k_dim // 128
    # Construct [T, K, G] with stride (K, 1, T*K).
    x_raw = torch.full((g_count, tokens, k_dim), 1, dtype=torch.uint8).view(
        b12x_mod.MXFP8_VALUE_DTYPE
    )
    x_val = _FakeCudaTensor(x_raw.permute(1, 2, 0))
    w_raw = torch.full((g_count, n_dim, k_dim), 1, dtype=torch.uint8).view(
        b12x_mod.MXFP8_VALUE_DTYPE
    )
    w_val = _FakeCudaTensor(w_raw.permute(1, 2, 0))
    x_smma = _FakeCudaTensor(
        torch.zeros((g_count, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8).permute(
            3, 4, 1, 5, 2, 0
        )
    )
    w_smma = _FakeCudaTensor(
        torch.zeros((g_count, n_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8).permute(
            3, 4, 1, 5, 2, 0
        )
    )
    x_q = SimpleNamespace(values=x_val, scale_mma=x_smma)
    packed = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=w_val,
        scale_mma=w_smma,
        num_groups=g_count,
        out_features=n_dim,
        in_features=k_dim,
    )

    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "0")
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_q, packed, tokens=tokens, out_dtype=torch.bfloat16
        )
        is None
    )

    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "1")
    bmm_out = b12x_bmm_mod._try_cublas_grouped_dense_gemm(
        x_q, packed, tokens=tokens, out_dtype=torch.bfloat16
    )
    assert isinstance(bmm_out, torch.Tensor)
    assert bmm_out.shape == (tokens, g_count, n_dim)
    assert bmm_calls == [4096, 16, 4096, 16]
    assert torch.all(bmm_out[:4096] == 1.5)
    assert torch.all(bmm_out[4096:] == 2.5)

    # _can_overlap_split_wq_b_out relaxes ready_rows/tail_rows % 16 under Opt14-C.
    attn: attn_mod.DeepseekV4Attention = object.__new__(
        cast(Any, attn_mod.DeepseekV4Attention)
    )
    torch.nn.Module.__init__(attn)
    wq_b: Any = object.__new__(engram_mod.ColumnParallelLinear)
    torch.nn.Module.__init__(wq_b)
    wq_b.requires_unquantized_input = False
    wq_b.bias = None
    wq_b.gather_output = False
    wq_b.return_bias = False
    wq_b.output_size_per_partition = 128
    wq_b.quant_method = SimpleNamespace(
        kernel=object.__new__(b12x_mod.B12xMxfp8LinearKernel)
    )
    wq_b.b12x_mxfp8_packed_weight = object()
    attn.wq_b = wq_b

    monkeypatch.setenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "2")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "1")
    assert attn._can_overlap_split_wq_b_out(2819, 1003, torch.bfloat16) is True
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "0")
    assert attn._can_overlap_split_wq_b_out(2819, 1003, torch.bfloat16) is False
    assert attn._can_overlap_split_wq_b_out(2816, 1008, torch.bfloat16) is True


@pytest.mark.cpu_test
def test_green_ctx_cached_aux_stream_and_engram_cg_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. get_cached_compute_aux_stream returns cached stream without driver calls.
    green_ctx_mod.reset_comm_compute_green_ctx_cache()
    fake_aux = cast(torch.cuda.Stream, SimpleNamespace(name="aux"))
    fake_ctx = cast(Any, SimpleNamespace(device_index=0))
    monkeypatch.setitem(green_ctx_mod._COMM_COMPUTE_GREEN_CTXS, 0, fake_ctx)
    monkeypatch.setitem(green_ctx_mod._COMPUTE_AUX_STREAMS, 0, (fake_aux, 123))
    assert green_ctx_mod.get_cached_compute_aux_stream(0) is fake_aux
    green_ctx_mod.reset_comm_compute_green_ctx_cache()
    assert green_ctx_mod.get_cached_compute_aux_stream(0) is None

    # 2. Engram.prefetch_reserved_ctas & try_precompute_wkv_cublas(allow_capture=True).
    eng = object.__new__(engram_mod.Engram)
    torch.nn.Module.__init__(eng)
    eng.dim = 16
    eng.hc_mult = 4
    eng._batch = None
    eng.kv_shards = 1
    eng._gather_columns = None
    eng.use_sequence_parallel = False
    eng.wkv_row = None
    eng._prefetch_stream = cast(Any, SimpleNamespace())
    eng.embed_tokens = cast(
        Any,
        SimpleNamespace(
            tp_size=1,
            dp_size=1,
            cpu_offload=True,
            part_n_hash_cols=8,
            _num_sms=188,
        ),
    )
    assert eng.prefetch_reserved_ctas(torch.device("cpu")) > 0
    eng._prefetch_stream = None
    assert eng.prefetch_reserved_ctas(torch.device("cpu")) == 0

    wkv: Any = object.__new__(engram_mod.ColumnParallelLinear)
    torch.nn.Module.__init__(wkv)
    wkv.requires_unquantized_input = False
    wkv.bias = None
    wkv.gather_output = False
    wkv.return_bias = False
    wkv.output_size_per_partition = 80
    wkv.quant_method = SimpleNamespace(
        kernel=object.__new__(b12x_mod.B12xMxfp8LinearKernel)
    )
    wkv.b12x_mxfp8_packed_weight = object()
    eng.wkv = wkv

    seen_allow_capture: list[bool] = []

    def _fake_cublas_out(
        layer: Any, x: torch.Tensor, out: torch.Tensor, *, allow_capture: bool = False
    ) -> bool:
        del layer, x
        seen_allow_capture.append(allow_capture)
        out.zero_()
        return True

    monkeypatch.setattr(
        b12x_mod, "apply_cublas_mxfp8_packed_linear_out", _fake_cublas_out
    )
    monkeypatch.setattr(engram_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        eng,
        "embed",
        lambda h: torch.zeros((int(h.shape[0]), 2, 8), dtype=torch.bfloat16),
    )
    hash_32 = _FakeCudaTensor(torch.zeros((32, 2), dtype=torch.int64))
    assert eng.try_precompute_wkv_cublas(hash_32, allow_capture=False) is None
    res = eng.try_precompute_wkv_cublas(hash_32, allow_capture=True)
    assert res is not None and seen_allow_capture == [True]

    # 3. flashinfer_rdma TLS hooks (SM reserve & post-MoE1 overlap).
    rdma_mod.pop_pending_engram_moe_sms_reserve()
    rdma_mod.pop_pending_post_moe1_overlap()
    rdma_mod.register_pending_engram_moe_sms_reserve(8)
    assert rdma_mod.pop_pending_engram_moe_sms_reserve() == 8
    assert rdma_mod.pop_pending_engram_moe_sms_reserve() == 0

    fired: list[int] = []
    rdma_mod.register_pending_post_moe1_overlap(lambda: fired.append(1))
    cb = rdma_mod.pop_pending_post_moe1_overlap()
    assert cb is not None
    cb()
    assert fired == [1]
    assert rdma_mod.pop_pending_post_moe1_overlap() is None

    # 4. DeepseekV4Model._run_layers arms 12-1A SM reserve and 12-1B C1 overlap.
    model_stub = object.__new__(dsv41_model.DeepseekV4Model)
    torch.nn.Module.__init__(model_stub)
    model_stub.start_layer = 0
    model_stub.aux_hidden_state_layers = ()
    model_stub.use_sequence_parallel = False
    model_stub.token_parallel_step = False
    model_stub.token_parallel_end = 0
    monkeypatch.setattr(model_stub, "_mega_gate_metadata", lambda _ids: None)
    monkeypatch.setattr(dsv41_model, "dbo_enabled", lambda: False)
    monkeypatch.setattr(dsv41_model, "in_piecewise_cudagraph", lambda: False)
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM", "1")
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_CG_WKV_OVERLAP", "1")

    observed_sms: list[int] = []
    observed_precomputed: list[Any] = []
    sentinel_pre = (torch.zeros((16, 8)), None)

    class _FakeEpLayer(dsv41_model.DeepseekV4DecoderLayer):
        def __init__(self, lid: int, engram_obj: Any = None) -> None:
            torch.nn.Module.__init__(self)
            self.lid = lid
            self.engram = engram_obj
            self.attn = cast(Any, SimpleNamespace(_engram_in_flight=False))
            self.fuse_mhc_all_reduce = False
            self.use_sequence_parallel = False
            self.token_parallel_step = False
            self.token_parallel = False
            self.ffn = cast(
                Any,
                SimpleNamespace(
                    experts=SimpleNamespace(
                        routed_experts=SimpleNamespace(
                            quant_method=SimpleNamespace(
                                moe_kernel=SimpleNamespace(
                                    prepare_finalize=SimpleNamespace(
                                        supports_expert_pipeline=lambda: True
                                    )
                                )
                            )
                        )
                    )
                ),
            )

        def forward(
            self,
            x: Any,
            positions: Any,
            input_ids: Any,
            pre_mix: Any = None,
            post_mix: Any = None,
            res_mix: Any = None,
            residual: Any = None,
            engram_hashes: Any = None,
            engram_mask: Any = None,
            *,
            capture_previous_aux: bool = False,
            mega_gate_metadata: Any = None,
            precomputed_engram: Any = None,
        ) -> tuple[Any, Any, Any, Any, Any, Any]:
            del positions, input_ids, engram_hashes, engram_mask
            del capture_previous_aux, mega_gate_metadata
            observed_sms.append(rdma_mod.pop_pending_engram_moe_sms_reserve())
            observed_precomputed.append(precomputed_engram)
            overlap_cb = rdma_mod.pop_pending_post_moe1_overlap()
            if overlap_cb is not None:
                overlap_cb()
            return x, residual, post_mix, res_mix, pre_mix, None

    l1_engram = SimpleNamespace(
        layer_hash_index=0,
        _prefetch_stream=None,
        try_precompute_wkv_cublas=lambda _h, allow_capture=False: (
            sentinel_pre if allow_capture else None
        ),
    )
    l2_late_engram = SimpleNamespace(
        layer_hash_index=1,
        _prefetch_stream=object(),
        prefetch_reserved_ctas=lambda _dev: 8,
    )
    model_stub.layers = cast(
        Any,
        torch.nn.ModuleList(
            [
                _FakeEpLayer(0, None),
                _FakeEpLayer(1, l1_engram),
                _FakeEpLayer(2, l2_late_engram),
            ]
        ),
    )
    dummy = torch.zeros((16, 8))
    model_stub._run_layers(
        range(3),
        dummy,
        torch.arange(16),
        None,
        dummy,
        dummy,
        dummy,
        dummy,
        {},
        engram_hashes=torch.zeros((16, 2), dtype=torch.int64),
    )
    assert observed_sms == [8, 0, 0]
    assert observed_precomputed == [None, sentinel_pre, None]
    assert rdma_mod.pop_pending_engram_moe_sms_reserve() == 0
    assert rdma_mod.pop_pending_post_moe1_overlap() is None


@pytest.mark.cpu_test
def test_m16_zeropad_envs_and_single_launch_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_MXFP8_CUBLAS_M16_ZEROPAD" in envs.environment_variables
    assert "VLLM_MXFP8_CUBLAS_M16_ZEROPAD" in COMPILE_FACTORS
    monkeypatch.delenv("VLLM_MXFP8_CUBLAS_M16_ZEROPAD", raising=False)
    assert envs.VLLM_MXFP8_CUBLAS_M16_ZEROPAD is True
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_M16_ZEROPAD", "0")
    assert envs.VLLM_MXFP8_CUBLAS_M16_ZEROPAD is False
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_M16_ZEROPAD", "1")
    assert envs.VLLM_MXFP8_CUBLAS_M16_ZEROPAD is True

    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "1")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_M16_ZEROPAD", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_WARMED_DEVICES", {0})

    k, n = 128, 128
    m_unaligned = 4101
    m_pad = (m_unaligned + 15) & ~15
    assert m_pad == 4112

    layer = torch.nn.Module()
    pw = SimpleNamespace(out_features=n, in_features=k, padded_in_features=k)
    w_val = _FakeCudaTensor(torch.ones((n, k), dtype=torch.uint8))
    w_sf = _FakeCudaTensor(torch.ones((n * k // 32,), dtype=torch.uint8))
    setattr(layer, "b12x_mxfp8_packed_weight", pw)
    setattr(layer, "_cublas_mxfp8_weight_cache", (id(pw), w_val, w_sf))

    # 1. Producer-tagged zero-padded QuantizedActivation runs in 1 _F_SCALED_MM call.
    mm_rows: list[int] = []

    def _fake_single_mm(
        a: torch.Tensor, b_t: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        del kwargs
        mm_rows.append(int(a.shape[0]))
        return torch.full(
            (int(a.shape[0]), int(b_t.shape[1])), 3.5, dtype=torch.bfloat16
        )

    monkeypatch.setattr(b12x_mod, "_F_SCALED_MM", _fake_single_mm)
    m_tiles = (m_pad + 127) // 128
    qa_buf = _FakeCudaTensor(
        torch.zeros((m_pad, k), dtype=torch.uint8).view(b12x_mod.MXFP8_VALUE_DTYPE)
    )
    qa_view = qa_buf[:m_unaligned]
    b12x_mod._attach_m16_padded_2d(qa_view, qa_buf)
    qa_scale = _FakeCudaTensor(
        torch.ones((m_tiles, k // 128, 32, 4, 4), dtype=torch.uint8)
    )
    qa = QuantizedActivation(
        data=qa_view,
        scale=qa_scale,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((m_unaligned, k)),
        quant_key=kMxfp8Dynamic,
    )
    out_preq = b12x_mod._try_cublas_mxfp8_prequantized(layer, qa, None)
    assert out_preq is not None
    assert out_preq.shape == (m_unaligned, n)
    assert mm_rows == [m_pad]
    assert torch.all(out_preq == 3.5)

    # 2. Tagged padded output in apply_cublas_mxfp8_packed_linear_out runs in 1 call.
    def _empty_rows(rows: int, cols: int, device: torch.device) -> Any:
        vals = torch.full((rows, cols), 9, dtype=torch.uint8, device=device)
        scale_rows = torch.zeros((rows, cols // 32), dtype=torch.uint8, device=device)
        mt = (rows + 127) // 128
        base = torch.zeros(
            (1, mt, cols // 128, 32, 4, 4), dtype=torch.uint8, device=device
        )
        return SimpleNamespace(
            values=vals, scale_rows=scale_rows, scale_mma=base.permute(3, 4, 1, 5, 2, 0)
        )

    def _quant_rows(
        inp: torch.Tensor,
        vals: torch.Tensor,
        scale_rows: torch.Tensor,
        scale_mma: torch.Tensor,
        *,
        expected_m: int,
    ) -> None:
        del scale_rows, scale_mma, expected_m
        vals[: int(inp.shape[0])].fill_(1)

    v2_rows: list[int] = []

    def _fake_v2_out(
        a: torch.Tensor, b_t: torch.Tensor, *args: Any, out: torch.Tensor
    ) -> None:
        del b_t, args
        v2_rows.append(int(a.shape[0]))
        assert torch.all(a[37:] == 0)
        out.fill_(2.25)

    monkeypatch.setattr(
        b12x_mod, "_get_b12x_row_quantizers", lambda: (_empty_rows, _quant_rows)
    )
    monkeypatch.setattr(b12x_mod, "_ATEN_SCALED_MM_V2_OUT", _fake_v2_out)
    x37 = _FakeCudaTensor(torch.ones((37, k), dtype=torch.bfloat16))
    out48 = _FakeCudaTensor(torch.empty((48, n), dtype=torch.bfloat16))
    out37 = out48[:37]
    b12x_mod._attach_m16_padded_out(out37, out48)
    assert b12x_mod.apply_cublas_mxfp8_packed_linear_out(layer, x37, out37) is True
    assert v2_rows == [48]
    assert torch.all(out37 == 2.25)

    # 3. Pre-padded grouped BMM runs 1 aligned call per group (zero tail split).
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
    monkeypatch.setattr(b12x_bmm_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(b12x_bmm_mod, "dbo_enabled", lambda: False)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

    class _FakeStream:
        cuda_stream = 88

        def wait_stream(self, _other: object) -> None:
            pass

    fake_cur = _FakeStream()
    fake_aux = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: fake_cur)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setitem(b12x_bmm_mod._CUBLAS_BMM_AUX_STREAMS, 0, cast(Any, fake_aux))

    bmm_rows: list[int] = []

    def _fake_bmm_v2(
        a: torch.Tensor, b_t: torch.Tensor, *args: Any, out: torch.Tensor
    ) -> None:
        del b_t, args
        bmm_rows.append(int(a.shape[0]))
        out.fill_(1.75)

    monkeypatch.setattr(b12x_bmm_mod, "_ATEN_SCALED_MM_V2_OUT", _fake_bmm_v2)

    g_count = 2
    x_raw = torch.zeros((g_count, m_pad, k), dtype=torch.uint8).view(
        b12x_mod.MXFP8_VALUE_DTYPE
    )
    x_val = _FakeCudaTensor(x_raw.permute(1, 2, 0))
    b12x_mod._attach_m16_grouped_meta(x_val, m_unaligned, scales_clean=True)
    w_raw = torch.ones((g_count, n, k), dtype=torch.uint8).view(
        b12x_mod.MXFP8_VALUE_DTYPE
    )
    w_val_g = _FakeCudaTensor(w_raw.permute(1, 2, 0))
    x_smma = _FakeCudaTensor(
        torch.full(
            (g_count, m_tiles, k // 128, 32, 4, 4), 127, dtype=torch.uint8
        ).permute(3, 4, 1, 5, 2, 0)
    )
    w_smma = _FakeCudaTensor(
        torch.ones(
            (g_count, (n + 127) // 128, k // 128, 32, 4, 4), dtype=torch.uint8
        ).permute(3, 4, 1, 5, 2, 0)
    )
    packed = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=w_val_g,
        scale_mma=w_smma,
        num_groups=g_count,
        out_features=n,
        in_features=k,
    )
    bmm_out = b12x_bmm_mod._try_cublas_grouped_dense_gemm(
        SimpleNamespace(values=x_val, scale_mma=x_smma),
        packed,
        tokens=m_unaligned,
        out_dtype=torch.bfloat16,
    )
    assert isinstance(bmm_out, torch.Tensor)
    assert bmm_out.shape == (m_unaligned, g_count, n)
    assert bmm_rows == [m_pad, m_pad]
    assert torch.all(bmm_out == 1.75)


@pytest.mark.cpu_test
def test_b12x_quant_rows_optional_none_scale_rows_probe_and_call_sites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """b12x and b12x_bmm probe once whether `quantize_mxfp8_rows_cute` supports
    `scale_rows=None`, passing `None` on dead-store dense GEMM call sites when
    supported and safely falling back to `rows.scale_rows` on older FlashInfer."""
    import sys
    import types

    # 1. Module-level `_get_compiled_mxfp8_rows_quant` probe (new vs old FlashInfer).
    new_mod = types.ModuleType("_fake_fi_new_mxfp8_rows")

    def _compiled_new(k, dtype, sw, th, vo, ma, *, write_scale_rows: bool = True):
        del k, dtype, sw, th, vo, ma, write_scale_rows

    def _quant_new(source, values, scale_rows, scale_mma, *, expected_m=None):
        del source, values, scale_rows, scale_mma, expected_m

    _quant_new.__module__ = new_mod.__name__
    new_mod._get_compiled_mxfp8_rows_quant = _compiled_new  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, new_mod.__name__, new_mod)
    assert b12x_mod._quant_rows_supports_none_scale_rows(_quant_new) is True

    old_mod = types.ModuleType("_fake_fi_old_mxfp8_rows")

    def _compiled_old(k, dtype, sw, th, vo, ma):
        del k, dtype, sw, th, vo, ma

    def _quant_old(source, values, scale_rows, scale_mma, *, expected_m=None):
        del source, values, scale_rows, scale_mma, expected_m

    _quant_old.__module__ = old_mod.__name__
    old_mod._get_compiled_mxfp8_rows_quant = _compiled_old  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, old_mod.__name__, old_mod)
    assert b12x_mod._quant_rows_supports_none_scale_rows(_quant_old) is False

    # 2. Annotation fallback probe for callables without compiled helper.
    def _quant_opt_ann(
        src: torch.Tensor,
        vals: torch.Tensor,
        scale_rows: torch.Tensor | None,
        scale_mma: torch.Tensor,
        *,
        expected_m: int,
    ) -> None:
        del src, vals, scale_rows, scale_mma, expected_m

    def _quant_req_ann(
        src: torch.Tensor,
        vals: torch.Tensor,
        scale_rows: torch.Tensor,
        scale_mma: torch.Tensor,
        *,
        expected_m: int,
    ) -> None:
        del src, vals, scale_rows, scale_mma, expected_m

    assert b12x_mod._quant_rows_supports_none_scale_rows(_quant_opt_ann) is True
    assert b12x_mod._quant_rows_supports_none_scale_rows(_quant_req_ann) is False

    # 3. End-to-end call-site verification in b12x._try_cublas_mxfp8_packed & b12x_bmm.
    _make_fake_scaled_mm_env(monkeypatch)
    monkeypatch.setenv("VLLM_PREFILL_POST_GEMM_QUANT", "0")
    monkeypatch.setenv("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(b12x_mod.envs, "VLLM_BATCH_INVARIANT", False)

    m, k, n = 1024, 128, 128
    layer: Any = torch.nn.Module()
    pw = SimpleNamespace(out_features=n, in_features=k, padded_in_features=k)
    w_val = _FakeCudaTensor(torch.ones((n, k), dtype=torch.uint8))
    w_sf = _FakeCudaTensor(torch.ones((n * k // 32,), dtype=torch.uint8))
    layer.b12x_mxfp8_packed_weight = pw
    layer._cublas_mxfp8_weight_cache = (id(pw), w_val, w_sf)

    def _empty_rows(m_req: int, k_req: int, *, device: torch.device):
        m_tiles = (m_req + 127) // 128
        k_tiles = k_req // 128
        base = torch.zeros((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8)
        return SimpleNamespace(
            values=_FakeCudaTensor(
                torch.empty((m_req, k_req), dtype=b12x_mod.MXFP8_VALUE_DTYPE)
            ),
            scale_rows=torch.empty((m_req, k_req // 32), dtype=torch.uint8),
            scale_mma=base.permute(3, 4, 1, 5, 2, 0),
        )

    monkeypatch.setattr(
        b12x_mod,
        "_F_SCALED_MM",
        lambda a, b_t, **kw: torch.zeros(
            (a.shape[0], b_t.shape[1]), dtype=torch.bfloat16
        ),
    )
    inp = _FakeCudaTensor(torch.ones((m, k), dtype=torch.bfloat16))

    seen_none: list[object] = []

    def _quant_supports_none(
        src: torch.Tensor,
        vals: torch.Tensor,
        scale_rows: torch.Tensor | None,
        scale_mma: torch.Tensor,
        *,
        expected_m: int,
    ) -> None:
        del src, vals, scale_mma, expected_m
        seen_none.append(scale_rows)

    seen_legacy: list[object] = []

    def _quant_legacy(
        src: torch.Tensor,
        vals: torch.Tensor,
        scale_rows: torch.Tensor,
        scale_mma: torch.Tensor,
        *,
        expected_m: int,
    ) -> None:
        del src, vals, scale_mma, expected_m
        seen_legacy.append(scale_rows)

    monkeypatch.setattr(
        b12x_mod,
        "_get_b12x_row_quantizers",
        lambda: (_empty_rows, _quant_supports_none),
    )
    assert b12x_mod._try_cublas_mxfp8_packed(layer, inp, pw, None) is not None
    assert seen_none == [None]

    monkeypatch.setattr(
        b12x_mod, "_get_b12x_row_quantizers", lambda: (_empty_rows, _quant_legacy)
    )
    assert b12x_mod._try_cublas_mxfp8_packed(layer, inp, pw, None) is not None
    assert len(seen_legacy) == 1 and isinstance(seen_legacy[0], torch.Tensor)

    # b12x_bmm helper passes None vs rows.scale_rows identically.
    rows_sample = _empty_rows(128, 128, device=torch.device("cpu"))
    assert (
        b12x_bmm_mod._dense_gemm_scale_rows_arg(_quant_supports_none, rows_sample)
        is None
    )
    assert (
        b12x_bmm_mod._dense_gemm_scale_rows_arg(_quant_legacy, rows_sample)
        is rows_sample.scale_rows
    )
