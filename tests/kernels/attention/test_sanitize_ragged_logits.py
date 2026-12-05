# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ragged DSA indexer logits sanitization (`sanitize_ragged_logits`)
and its wiring in `SparseIndexerTopk.forward_prefill`."""

import sys
import types
from typing import Any
from unittest import mock

import pytest
import torch

from vllm.model_executor.kernels.attention.dsa import indexer_layout
from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
    sanitize_ragged_logits,
)
from vllm.model_executor.layers import indexer_topk as indexer_topk_mod

# All tricky IEEE-754 FP32 bit patterns:
# +0, -0, +subnormal, -subnormal, normal, +/-FLT_MAX, +/-inf, +/-qNaN, payload NaNs.
_EDGE_BITS = torch.tensor(
    [
        0x00000000,  # +0.0
        -0x80000000,  # -0.0
        0x00000001,  # +min subnormal
        -0x7FFFFFFF,  # -min subnormal
        0x3F800000,  # +1.0
        -0x40800000,  # -1.0
        0x7F7FFFFF,  # +FLT_MAX
        -0x00800001,  # -FLT_MAX
        0x7F800000,  # +inf
        -0x00800000,  # -inf
        0x7F800001,  # +sNaN (min payload)
        0x7FC00000,  # +qNaN
        0x7FFFFFFF,  # +NaN (max payload)
        -0x007FFFFF,  # -sNaN (min payload)
        -0x00400000,  # -qNaN
        -0x00000001,  # -NaN (max payload)
    ],
    dtype=torch.int32,
)


def _reference_sanitize(logits: torch.Tensor) -> torch.Tensor:
    return (
        torch.nan_to_num(logits, nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
        .add_(0.0)
        .contiguous()
    )


def _bit_op_formula(bits: torch.Tensor) -> torch.Tensor:
    """Exact int32 bit manipulation used inside `_sanitize_ragged_logits_kernel`."""
    neg_inf = torch.tensor(-0x00800000, dtype=torch.int32, device=bits.device)
    neg_zero = torch.tensor(-0x80000000, dtype=torch.int32, device=bits.device)
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    out = torch.where(is_nan, neg_inf, bits)
    out = torch.where(out == neg_zero, torch.zeros_like(out), out)
    return out


def test_ieee754_bit_formula_matches_nan_to_num_add_zero_bit_for_bit() -> None:
    torch.manual_seed(0)
    rand_bits = torch.randint(-(2**31), 2**31 - 1, (4096,), dtype=torch.int32)
    bits = torch.cat([_EDGE_BITS, rand_bits])
    vals = bits.view(torch.float32)

    ref_bits = _reference_sanitize(vals).view(torch.int32)
    got_bits = _bit_op_formula(bits)
    assert torch.equal(got_bits, ref_bits)


def test_sanitize_ragged_logits_cpu_fallback_preserves_input_and_semantics() -> None:
    edge_vals = _EDGE_BITS.view(torch.float32)
    padded = torch.empty((4, 32), dtype=torch.float32)
    padded[:, :16] = edge_vals.unsqueeze(0)
    padded[:, 16:] = float("nan")
    # Non-contiguous padded-stride view (stride(0) == 32 > width == 16).
    logits = padded[:, :16]
    snapshot = logits.view(torch.int32).clone()

    row_ends = torch.tensor([16, 0, 10, 16], dtype=torch.int32)
    out = sanitize_ragged_logits(logits, None, row_ends)

    assert out.is_contiguous()
    assert out.shape == logits.shape
    # Caller's logits must not be mutated.
    assert torch.equal(logits.view(torch.int32), snapshot)
    assert torch.equal(
        out.view(torch.int32), _reference_sanitize(logits).view(torch.int32)
    )


@pytest.mark.parametrize("shape", [(0, 16), (4, 0)])
def test_sanitize_ragged_logits_empty_tensors(shape: tuple[int, int]) -> None:
    logits = torch.empty(shape, dtype=torch.float32)
    row_ends = torch.zeros(shape[0], dtype=torch.int32)
    out = sanitize_ragged_logits(logits, None, row_ends)
    assert out.shape == shape
    assert out.is_contiguous()


@pytest.mark.parametrize("has_starts", [False, True])
def test_sanitize_ragged_logits_cuda_triton_dispatch_arguments(
    monkeypatch: pytest.MonkeyPatch,
    has_starts: bool,
) -> None:
    """Verify Triton dispatch geometry, int32 view on padded strides, and
    2D CTA split calculation without requiring a live GPU."""
    launches: list[dict[str, Any]] = []

    class _FakeKernel:
        def __getitem__(self, grid: Any):
            def _launch(*args: Any, **kwargs: Any) -> None:
                launches.append({"grid": grid, "args": args, "kwargs": kwargs})

            return _launch

    class _FakeCudaTensor:
        """Wraps a real CPU FP32 tensor while reporting `is_cuda=True`."""

        def __init__(self, inner: torch.Tensor) -> None:
            self._t = inner
            self.shape = inner.shape
            self.dtype = inner.dtype
            self.device = SimpleNamespace(index=0)  # patched below
            self.is_cuda = True

        def stride(self, dim: int) -> int:
            return self._t.stride(dim)

        def view(self, dtype: torch.dtype) -> torch.Tensor:
            return self._t.view(dtype)

    from types import SimpleNamespace

    num_rows, width, pitch = 96, 131072, 131136
    raw = torch.zeros((num_rows, pitch), dtype=torch.float32)[:, :width]
    fake_logits = _FakeCudaTensor(raw)
    fake_logits.device = torch.device("cpu")

    orig_empty = torch.empty

    def _cpu_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        kwargs["device"] = torch.device("cpu")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(indexer_layout, "HAS_TRITON", True)
    monkeypatch.setattr(indexer_layout, "num_compute_units", lambda _idx: 148)
    monkeypatch.setattr(indexer_layout, "_sanitize_ragged_logits_kernel", _FakeKernel())
    monkeypatch.setattr(torch, "empty", _cpu_empty)

    row_starts = torch.full((num_rows,), 3, dtype=torch.int32) if has_starts else None
    row_ends = torch.full((num_rows,), 2048, dtype=torch.int32)

    out = sanitize_ragged_logits(fake_logits, row_starts, row_ends)  # type: ignore[arg-type]

    assert out.shape == (num_rows, width)
    assert out.is_contiguous()
    assert len(launches) == 1
    # ctas = 2 * 148 = 296 -> splits = min(cdiv(131072, 1024)=128, 296 // 96 = 3) = 3.
    assert launches[0]["grid"] == (96, 3)
    args = launches[0]["args"]
    kwargs = launches[0]["kwargs"]
    assert args[0].dtype == torch.int32 and args[0].stride() == (pitch, 1)
    assert args[1].dtype == torch.int32 and args[1].is_contiguous()
    assert args[4] == pitch
    assert args[5] == width
    assert args[6] == width
    assert kwargs["HAS_ROW_STARTS"] is has_starts
    assert kwargs["BLOCK"] == 1024


def test_forward_prefill_flashinfer_uses_sanitize_ragged_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`SparseIndexerTopk.forward_prefill(..., backend='flashinfer')` must call
    `sanitize_ragged_logits` instead of full-buffer `torch.nan_to_num`."""
    captured: dict[str, Any] = {}

    def _fake_sanitize(
        logits: torch.Tensor,
        row_starts: torch.Tensor | None,
        row_ends: torch.Tensor,
    ) -> torch.Tensor:
        captured["sanitize_args"] = (logits, row_starts, row_ends)
        return logits.clone().contiguous()

    def _fake_top_k_ragged_transform(
        scores: torch.Tensor,
        offsets: torch.Tensor,
        lengths: torch.Tensor,
        k: int,
        **kwargs: Any,
    ) -> torch.Tensor:
        captured["topk_scores"] = scores
        captured["topk_offsets"] = offsets
        captured["topk_lengths"] = lengths
        captured["topk_k"] = k
        captured["topk_kwargs"] = kwargs
        return torch.full((scores.shape[0], k), -1, dtype=torch.int32)

    fake_topk_mod = types.ModuleType("flashinfer.topk")
    fake_topk_mod.TopKTieBreak = types.SimpleNamespace(SMALL="SMALL")  # type: ignore[attr-defined]
    fake_topk_mod.top_k_ragged_transform = _fake_top_k_ragged_transform  # type: ignore[attr-defined]
    fake_fi_mod = types.ModuleType("flashinfer")
    fake_fi_mod.topk = fake_topk_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi_mod)
    monkeypatch.setitem(sys.modules, "flashinfer.topk", fake_topk_mod)
    monkeypatch.setattr(indexer_topk_mod, "sanitize_ragged_logits", _fake_sanitize)
    nan_to_num_spy = mock.MagicMock(
        side_effect=AssertionError("forward_prefill must use sanitize_ragged_logits")
    )

    selector = object.__new__(indexer_topk_mod.SparseIndexerTopk)
    torch.nn.Module.__init__(selector)
    monkeypatch.setattr(
        selector, "resolve_prefill_backend", lambda *_a, **_kw: "flashinfer"
    )

    logits = torch.randn(4, 32, dtype=torch.float32)
    row_starts = torch.tensor([0, 3, 5, 10], dtype=torch.int32)
    row_ends = torch.tensor([16, 12, 5, 20], dtype=torch.int32)
    topk_indices = torch.zeros((4, 8), dtype=torch.int32)

    with mock.patch.object(indexer_topk_mod.torch, "nan_to_num", nan_to_num_spy):
        selector.forward_prefill(logits, row_starts, row_ends, topk_indices, 8)

    nan_to_num_spy.assert_not_called()
    assert captured["sanitize_args"] == (logits, row_starts, row_ends)
    assert captured["topk_scores"].is_contiguous()
    assert torch.equal(captured["topk_lengths"], row_ends - row_starts)
    assert captured["topk_k"] == 8
    assert captured["topk_kwargs"]["dsa_graph_safe"] is True
    assert torch.equal(topk_indices, torch.full((4, 8), -1, dtype=torch.int32))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel"
)
@pytest.mark.parametrize("has_starts", [False, True])
@pytest.mark.parametrize("padded_stride", [False, True])
def test_sanitize_ragged_logits_cuda_triton_exact_parity(
    has_starts: bool,
    padded_stride: bool,
) -> None:
    torch.manual_seed(42)
    num_rows, width = 16, 4096
    pitch = width + 64 if padded_stride else width
    buf = torch.randn((num_rows, pitch), dtype=torch.float32, device="cuda")
    # Fill every row's start and tail with nasty IEEE-754 patterns.
    edge_cuda = _EDGE_BITS.to("cuda").view(torch.float32)
    buf[:, :16] = edge_cuda.unsqueeze(0)
    buf[:, 1020:1036] = edge_cuda.unsqueeze(0)
    buf[:, width - 16 : width] = edge_cuda.unsqueeze(0)
    logits = buf[:, :width]
    snapshot = logits.view(torch.int32).clone()

    if has_starts:
        row_starts = torch.tensor(
            [0, 3, 5, 17, 1021, 5, 4096, 12, 0, 1, 7, 1024, 2049, 4080, 0, 33],
            dtype=torch.int32,
            device="cuda",
        )
        row_ends = torch.tensor(
            [
                16,
                20,
                5,
                1040,
                2050,
                3,
                4096,
                4096,
                0,
                2,
                1024,
                4096,
                4096,
                4096,
                4096,
                1030,
            ],
            dtype=torch.int32,
            device="cuda",
        )
    else:
        row_starts = None
        row_ends = torch.tensor(
            [
                0,
                1,
                16,
                17,
                1023,
                1024,
                1025,
                2048,
                4095,
                4096,
                0,
                5,
                512,
                1500,
                3000,
                4096,
            ],
            dtype=torch.int32,
            device="cuda",
        )

    out = sanitize_ragged_logits(logits, row_starts, row_ends)
    ref = _reference_sanitize(logits)

    assert out.is_contiguous()
    assert torch.equal(logits.view(torch.int32), snapshot)
    out_bits = out.view(torch.int32)
    ref_bits = ref.view(torch.int32)
    for r in range(num_rows):
        s = int(row_starts[r].item()) if row_starts is not None else 0
        e = int(row_ends[r].item())
        if s < e:
            assert torch.equal(out_bits[r, s:e], ref_bits[r, s:e])
