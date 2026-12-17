# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MXFP8 activation rule of the SM120 Humming and b12x paths."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize_reference,
    quantize_mxfp8_rows,
)
from vllm.platforms import current_platform


def test_scale_rounds_up_to_a_power_of_two():
    x = torch.zeros(4, 32)
    x[0, 0] = 448.0  # 448 * 2^0
    x[1, 0] = 449.0  # just above: 2^1, code 224.5 -> 224
    x[2, 3] = -3.5  # 448 * 2^-7
    # Row 3 is zero: the 1e-30 floor rounds up to 2^-99.
    codes, exponents = mxfp8_quantize_reference(x)
    assert exponents.tolist() == [127, 128, 120, 28]
    assert codes.float()[[0, 1, 2], [0, 0, 3]].tolist() == [448.0, 224.0, -448.0]
    assert not codes.float()[3].any()


def test_rows_on_cpu_follow_the_reference():
    x = (torch.randn(3, 256) * torch.tensor([[1e-3], [1.0], [1e3]])).bfloat16()
    codes, scales = quantize_mxfp8_rows(x)
    ref_codes, ref_exponents = mxfp8_quantize_reference(x.float().view(3, 8, 32))
    ref_bytes = ref_codes.view(torch.uint8).view(3, 256)
    assert torch.equal(codes.view(torch.uint8), ref_bytes)
    assert torch.equal(scales, ref_exponents)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="needs an FP8-capable CUDA GPU",
)
@pytest.mark.parametrize("rows", [1, 3, 517])
@pytest.mark.parametrize("hidden", [288, 7168])
def test_rows_kernel_matches_reference_into_strided_buffers(rows: int, hidden: int):
    g = torch.Generator("cuda").manual_seed(rows + hidden)
    scale = torch.exp(torch.randn(rows, 1, generator=g, device="cuda") * 4)
    x = (torch.randn(rows, hidden, generator=g, device="cuda") * scale).bfloat16()
    x[0, :32] = 0
    codes = torch.empty(rows, hidden + 64, dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.empty(rows, hidden // 32 + 8, dtype=torch.uint8, device="cuda")
    quantize_mxfp8_rows(x, codes[:, :hidden], scales[:, : hidden // 32])
    ref_codes, ref_exponents = mxfp8_quantize_reference(
        x.float().view(rows, hidden // 32, 32)
    )
    assert torch.equal(
        codes[:, :hidden].view(torch.uint8),
        ref_codes.view(torch.uint8).view(rows, hidden),
    )
    assert torch.equal(scales[:, : hidden // 32], ref_exponents)


def test_quantize_mxfp8_rows_passes_launch_pdl_with_gdc_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    from vllm.model_executor.layers.quantization.utils import mxfp8_activation as mod

    src = inspect.getsource(
        getattr(mod._quantize_mxfp8_rows_kernel, "fn", mod._quantize_mxfp8_rows_kernel)
    )
    assert "tl.extra.cuda.gdc_wait()" in src
    assert src.index("tl.extra.cuda.gdc_wait()") < src.index("tl.load(")

    captured_kwargs: list[dict[str, object]] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(*_args, **kwargs):
                captured_kwargs.append(kwargs)

            return _launch

    class _CudaLikeTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    monkeypatch.setattr(mod, "_quantize_mxfp8_rows_kernel", _FakeKernel())
    x = torch.zeros((4, 128), dtype=torch.bfloat16).as_subclass(_CudaLikeTensor)
    codes = torch.empty((4, 128), dtype=torch.float8_e4m3fn)
    scales = torch.empty((4, 4), dtype=torch.uint8)

    monkeypatch.setattr(mod.current_platform, "is_arch_support_pdl", lambda: True)
    monkeypatch.setattr(mod.current_platform, "is_cuda", lambda: True)
    quantize_mxfp8_rows(x, codes=codes, scales=scales)
    assert captured_kwargs[-1]["launch_pdl"] is True
    assert captured_kwargs[-1]["LAUNCH_PDL"] is True

    monkeypatch.setattr(mod.current_platform, "is_arch_support_pdl", lambda: False)
    monkeypatch.setattr(mod.current_platform, "is_cuda", lambda: True)
    quantize_mxfp8_rows(x, codes=codes, scales=scales)
    assert captured_kwargs[-1]["launch_pdl"] is False
    assert captured_kwargs[-1]["LAUNCH_PDL"] is False

    monkeypatch.setattr(mod.current_platform, "is_arch_support_pdl", lambda: False)
    monkeypatch.setattr(mod.current_platform, "is_cuda", lambda: False)
    quantize_mxfp8_rows(x, codes=codes, scales=scales)
    assert "launch_pdl" not in captured_kwargs[-1]
    assert captured_kwargs[-1]["LAUNCH_PDL"] is False


def test_swizzled_mxfp8_kernels_stride_align8_vectorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both swizzled MXFP8 quantizers scale `stride_x` by 8 under `STRIDE_ALIGN8`
    so Triton proves 16-byte alignment (`LDG.E.128`) with `stride_x` unspecialized,
    and fall back cleanly for unaligned strides or unaligned base pointers."""
    import inspect

    from vllm.model_executor.layers.quantization.utils import mxfp8_activation as mod

    for kern in (
        mod._quantize_mxfp8_rows_swizzled_kernel,
        mod._silu_and_mul_mxfp8_swizzled_kernel,
    ):
        src = inspect.getsource(getattr(kern, "fn", kern))
        assert "STRIDE_ALIGN8: tl.constexpr = False" in src
        assert "(rows_i64[:, None] * stride_x) * 8" in src
        assert "x_ptr + (row_offs + cols[None, :])" in src

    launches: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(*args, **kwargs):
                launches.append((args, kwargs))

            return _launch

    class _CudaLikeTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _make_cuda_like(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_CudaLikeTensor)

    monkeypatch.setattr(mod, "_quantize_mxfp8_rows_swizzled_kernel", _FakeKernel())
    monkeypatch.setattr(mod, "_silu_and_mul_mxfp8_swizzled_kernel", _FakeKernel())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod, "_SWIZZLED_QUANT_WARMED_KEYS", set())

    # 1. quantize_mxfp8_rows_swizzled: contiguous, aligned-strided, unaligned-strided,
    #    and misaligned base data_ptr (sliced by +1 BF16 element = +2 bytes).
    k = 256
    buf = torch.zeros((8, k + 16), dtype=torch.bfloat16)
    assert (buf.data_ptr() % 16) == 0

    cases_q = [
        ("contiguous", torch.zeros((8, k), dtype=torch.bfloat16), True),
        ("aligned_strided", buf[:, :k], True),
        (
            "unaligned_strided",
            torch.zeros((8, k + 2), dtype=torch.bfloat16)[:, :k],
            False,
        ),
        ("misaligned_ptr", buf[:, 1 : 1 + k], False),
    ]
    for tag, raw, expect_align8 in cases_q:
        launches.clear()
        mod._SWIZZLED_QUANT_WARMED_KEYS.clear()
        x = _make_cuda_like(raw)
        mod.quantize_mxfp8_rows_swizzled(x)
        assert len(launches) == 1, tag
        args, kwargs = launches[0]
        stride_arg = int(args[5])  # type: ignore[arg-type]
        align8 = bool(kwargs["STRIDE_ALIGN8"])
        assert align8 is expect_align8, tag
        assert stride_arg * (8 if align8 else 1) == raw.stride(0), tag
        assert mod.is_quantize_mxfp8_rows_swizzled_warmed(x.device, k) is expect_align8

    # 2. silu_and_mul_mxfp8_swizzled: contiguous, aligned-strided, unaligned-strided,
    #    and misaligned base data_ptr.
    n = 128
    width2 = 2 * n
    buf2 = torch.zeros((8, width2 + 16), dtype=torch.bfloat16)
    assert (buf2.data_ptr() % 16) == 0
    cases_s = [
        ("contiguous", torch.zeros((8, width2), dtype=torch.bfloat16), True),
        ("aligned_strided", buf2[:, :width2], True),
        (
            "unaligned_strided",
            torch.zeros((8, width2 + 2), dtype=torch.bfloat16)[:, :width2],
            False,
        ),
        ("misaligned_ptr", buf2[:, 1 : 1 + width2], False),
    ]
    for tag, raw, expect_align8 in cases_s:
        launches.clear()
        x = _make_cuda_like(raw)
        mod.silu_and_mul_mxfp8_swizzled(x)
        assert len(launches) == 1, tag
        args, kwargs = launches[0]
        stride_arg = int(args[5])  # type: ignore[arg-type]
        align8 = bool(kwargs["STRIDE_ALIGN8"])
        assert align8 is expect_align8, tag
        assert stride_arg * (8 if align8 else 1) == raw.stride(0), tag
