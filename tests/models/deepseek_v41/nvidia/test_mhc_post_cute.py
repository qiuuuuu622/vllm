# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SM120 CuTe DSL standalone mHC post-mix (`VLLM_DSV41_MHC_POST_CUTE`)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_test


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: object,
        is_cuda: bool = True,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda


def test_supports_sm120_mhc_post_cute_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from vllm.models.deepseek_v41.nvidia.ops import mhc as mhc_ops

    bf16 = torch.bfloat16
    fp32 = torch.float32
    x = _FakeTensor((32, 5120), dtype=bf16)
    res = _FakeTensor((32, 4, 5120), dtype=bf16)
    post_3d = _FakeTensor((32, 4, 1), dtype=fp32)
    post_2d = _FakeTensor((32, 4), dtype=fp32)
    comb = _FakeTensor((32, 4, 4), dtype=fp32)

    sm120_platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
    )
    sm90_platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 90,
    )

    monkeypatch.setattr(mhc_ops, "current_platform", sm120_platform)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Default OFF -> zero behavior change.
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_CUTE", "0")
    assert not mhc_ops.supports_sm120_mhc_post_cute(x, res, post_3d, comb)

    # Enabled on SM120 with valid shapes -> True for both [M,4,1] and [M,4].
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_CUTE", "1")
    assert mhc_ops.supports_sm120_mhc_post_cute(x, res, post_3d, comb)
    assert mhc_ops.supports_sm120_mhc_post_cute(x, res, post_2d, comb)

    # Non-SM120 -> False.
    monkeypatch.setattr(mhc_ops, "current_platform", sm90_platform)
    assert not mhc_ops.supports_sm120_mhc_post_cute(x, res, post_3d, comb)
    monkeypatch.setattr(mhc_ops, "current_platform", sm120_platform)

    # torch.compile tracing -> False.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not mhc_ops.supports_sm120_mhc_post_cute(x, res, post_3d, comb)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Invalid hidden alignment / hc / dtype / empty rows / CPU tensor -> False.
    assert not mhc_ops.supports_sm120_mhc_post_cute(
        _FakeTensor((32, 256), dtype=bf16),
        _FakeTensor((32, 4, 256), dtype=bf16),
        post_3d,
        comb,
    )
    assert not mhc_ops.supports_sm120_mhc_post_cute(
        x,
        _FakeTensor((32, 2, 5120), dtype=bf16),
        post_3d,
        comb,
    )
    assert not mhc_ops.supports_sm120_mhc_post_cute(
        _FakeTensor((32, 5120), dtype=fp32), res, post_3d, comb
    )
    assert not mhc_ops.supports_sm120_mhc_post_cute(
        _FakeTensor((0, 5120), dtype=bf16),
        _FakeTensor((0, 4, 5120), dtype=bf16),
        _FakeTensor((0, 4, 1), dtype=fp32),
        _FakeTensor((0, 4, 4), dtype=fp32),
    )
    assert not mhc_ops.supports_sm120_mhc_post_cute(
        _FakeTensor((32, 5120), dtype=bf16, is_cuda=False), res, post_3d, comb
    )


def _is_sm120_cuda() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability()
        return major == 12
    except Exception:
        return False


@pytest.mark.skipif(not _is_sm120_cuda(), reason="Requires SM120 CUDA GPU")
@pytest.mark.parametrize("rows", [1, 24, 192, 408])
@pytest.mark.parametrize("write_aux", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_mhc_post_cute_numerical_equivalence_sm120(
    rows: int,
    write_aux: bool,
    inplace: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_post_cute

    monkeypatch.setenv("VLLM_DSV41_MHC_POST_CUTE", "1")
    hidden = 5120
    torch.manual_seed(42)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device="cuda")
    post = torch.randn((rows, 4, 1), dtype=torch.float32, device="cuda") * 0.25
    comb = torch.randn((rows, 4, 4), dtype=torch.float32, device="cuda") * 0.25

    ref = (
        post * x.float().unsqueeze(1) + torch.einsum("mjk,mjd->mkd", comb, res.float())
    ).to(torch.bfloat16)
    ref_aux = ref.mean(dim=1)

    res_in = res.clone()
    out, aux = mhc_post_cute(
        x,
        res_in,
        post,
        comb,
        write_aux=write_aux,
        residual_out=res_in if inplace else None,
    )
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    if inplace:
        assert out.data_ptr() == res_in.data_ptr()
    if write_aux:
        torch.testing.assert_close(aux, ref_aux, atol=1e-2, rtol=1e-2)
    else:
        assert aux.shape == (0, hidden)
