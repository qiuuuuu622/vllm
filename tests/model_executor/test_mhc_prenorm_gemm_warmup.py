# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels.mhc import tilelang_kernels as mhc_tl_kernels
from vllm.model_executor.kernels.mhc import warmup as mhc_warmup
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry


@pytest.fixture
def mock_gpu(monkeypatch):
    def configure(*, capability: int, num_sms: int, cuda: bool = True) -> None:
        monkeypatch.setattr(
            mhc_warmup,
            "current_platform",
            SimpleNamespace(
                is_cuda=lambda: cuda,
                is_device_capability_family=lambda f: f == capability // 10 * 10,
                device_type="cpu",
            ),
        )
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device=0: SimpleNamespace(multi_processor_count=num_sms),
        )
        mhc_warmup.compute_num_split.cache_clear()

    yield configure
    mhc_warmup.compute_num_split.cache_clear()


@pytest.fixture
def raw_splits(mock_gpu):
    """SM90/132 SMs, capped at 64 for k=16384: grid 1..8 -> 64, 64, 44, ..., 16."""
    mock_gpu(capability=90, num_sms=132)


def _keys(num_splits, max_tokens=512, k=16384):
    return mhc_warmup.HCPrenormGemmKernel().get_warmup_keys(
        max_tokens=max_tokens, n=24, k=k, num_splits=num_splits
    )


def _pre_norm_keys(max_tokens: int, k: int = 20480, extra_splits: tuple[int, ...] = ()):
    return mhc_warmup.MHCPreNormKernel().get_warmup_keys(
        max_tokens=max_tokens,
        extra_splits=extra_splits,
        hidden_size=k // 4,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_eps=1e-6,
        hc_mult=4,
        use_pre_mix_in=True,
        rms_numel=k,
    )


def test_v4_warms_every_raw_split(raw_splits) -> None:
    keys = _keys(mhc_warmup.compute_mhc_num_splits)

    assert [key.n_splits for key in keys] == [16, 18, 22, 26, 33, 44, 64]
    assert {(key.n, key.k) for key in keys} == {(24, 16384)}


def test_v41_warms_only_its_rounded_splits(raw_splits) -> None:
    keys = _keys(mhc_warmup.compute_mhc_pre_num_splits)

    assert [key.n_splits for key in keys] == [16, 32, 64]
    small_k = _keys(mhc_warmup.compute_mhc_pre_num_splits, k=256)
    assert [key.n_splits for key in small_k] == [1]


@pytest.mark.parametrize(
    ("capability", "cuda", "expected"),
    [
        (120, True, 128),
        (121, True, 128),
        (100, True, 64),
        (103, True, 64),
        (90, True, 64),
        (120, False, 64),
    ],
)
def test_hc_prenorm_block_m_by_capability(
    mock_gpu, capability: int, cuda: bool, expected: int
) -> None:
    mock_gpu(capability=capability, num_sms=188, cuda=cuda)
    assert mhc_warmup._hc_prenorm_block_m() == expected


def test_sm120_split_k_avoids_cliff(mock_gpu) -> None:
    """RTX PRO 6000 (SM120, 188 SMs, BLOCK_M=128, K=20480): smooth 64->32->16->4->1."""
    mock_gpu(capability=120, num_sms=188)
    k = 20480  # num_block_k = 320, num_block_k // 4 = 80

    # 1..256 tokens -> 1..2 M-blocks -> raw splits 80 -> 64 (<= 128 CTAs)
    for m in (1, 64, 128, 129, 192, 256):
        assert mhc_warmup.compute_mhc_pre_num_splits(k, m) == 64
    # 257..640 tokens -> 3..5 M-blocks -> raw splits 62, 47, 37 -> 32 (<= 160 CTAs)
    for m in (257, 384, 385, 512, 513, 640):
        assert mhc_warmup.compute_mhc_pre_num_splits(k, m) == 32
    # 641..4736 tokens -> 6..37 M-blocks -> raw splits 31..5 -> 16
    for m in (641, 768, 1024, 1280, 4736):
        assert mhc_warmup.compute_mhc_pre_num_splits(k, m) == 16
    # 4737..12032 tokens -> 38..94 M-blocks -> raw splits 4..2 -> 4
    for m in (4737, 8192, 12032):
        assert mhc_warmup.compute_mhc_pre_num_splits(k, m) == 4
    # >= 12033 tokens -> >= 95 M-blocks -> raw split 1 -> 1
    assert mhc_warmup.compute_mhc_pre_num_splits(k, 12033) == 1


@pytest.mark.parametrize(
    ("capability", "num_sms"),
    [
        (90, 132),
        (100, 148),
    ],
)
def test_sm90_sm100_keep_block_m_64_with_32_bucket(
    mock_gpu, capability: int, num_sms: int
) -> None:
    """SM90/SM100 keep BLOCK_M=64 and step smoothly through the 32-split bucket."""
    mock_gpu(capability=capability, num_sms=num_sms)
    k = 20480

    # 1..128 tokens -> 1..2 M-blocks -> raw >= 66 -> 64
    for m in (1, 64, 65, 128):
        assert mhc_warmup.compute_mhc_pre_num_splits(k, m) == 64
    # 129..256 tokens -> 3..4 M-blocks -> raw in [33, 49] -> 32
    for m in (129, 192, 193, 256):
        assert mhc_warmup.compute_mhc_pre_num_splits(k, m) == 32
    # 257 tokens -> 5 M-blocks -> raw in {26, 29} -> 16
    assert mhc_warmup.compute_mhc_pre_num_splits(k, 257) == 16


@pytest.mark.parametrize(
    ("capability", "num_sms"),
    [
        (120, 188),
        (100, 148),
        (90, 132),
    ],
)
@pytest.mark.parametrize("max_tokens", [128, 256, 257, 512, 641, 1000, 8192])
def test_warmup_splits_match_every_runtime_token_count(
    mock_gpu, monkeypatch, capability: int, num_sms: int, max_tokens: int
) -> None:
    mock_gpu(capability=capability, num_sms=num_sms)
    monkeypatch.setattr(mhc_warmup, "is_deep_gemm_supported", lambda: True)
    k = 20480

    for num_splits in (
        mhc_warmup.compute_mhc_num_splits,
        mhc_warmup.compute_mhc_pre_num_splits,
    ):
        warmed = {key.n_splits for key in _keys(num_splits, max_tokens=max_tokens, k=k)}
        runtime = {num_splits(k, t) for t in range(1, max_tokens + 1)}
        assert warmed == runtime

    pre_norm_warmed = {
        key.n_splits for key in _pre_norm_keys(max_tokens=max_tokens, k=k)
    }
    pre_norm_runtime = {
        mhc_warmup.compute_mhc_pre_num_splits(k, t) for t in range(1, max_tokens + 1)
    }
    assert pre_norm_warmed == pre_norm_runtime


def test_mhc_pre_norm_warmup_keys_cover_extra_and_non_deep_gemm(
    mock_gpu, monkeypatch
) -> None:
    mock_gpu(capability=120, num_sms=188)
    monkeypatch.setattr(mhc_warmup, "is_deep_gemm_supported", lambda: True)
    keys = _pre_norm_keys(max_tokens=1024, k=20480, extra_splits=(8,))
    assert [key.n_splits for key in keys] == [8, 16, 32, 64]

    monkeypatch.setattr(mhc_warmup, "is_deep_gemm_supported", lambda: False)
    fallback_keys = _pre_norm_keys(max_tokens=1024, k=20480, extra_splits=(8,))
    assert [key.n_splits for key in fallback_keys] == [1, 8]


def test_tilelang_pre_big_fuse_dispatch_uses_arch_block_m(mock_gpu) -> None:
    """TileLang warmup dispatch agrees with compute_mhc_num_splits on SM120."""
    mock_gpu(capability=120, num_sms=188)
    k = 20480
    expected = mhc_warmup.compute_mhc_num_splits(k, 192)
    assert expected == 80  # BLOCK_M=128 -> grid_m=2 -> min(188//2, 80)

    key = mhc_tl_kernels.MhcPreBigFuseTileLangKernel().dispatch(
        hidden_size=5120,
        hc_mult=4,
        n_splits=1,
        is_broadcast=False,
        use_norm_weight=True,
        use_pre_gemm_splits=True,
        pre_gemm_k=k,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_eps=1e-6,
        num_tokens=192,
    )
    assert key.n_splits == expected

    fp8_key = mhc_tl_kernels.MhcPreBigFuseFp8TileLangKernel().dispatch(
        hidden_size=5120,
        fp8_stride=5120,
        scale_stride=1,
        scale_col=0,
        hc_mult=4,
        n_splits=1,
        write_bf16=True,
        use_pre_gemm_splits=True,
        pre_gemm_k=k,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_eps=1e-6,
        num_tokens=192,
    )
    assert fp8_key.n_splits == expected


def test_compile_matches_runtime_layout_once(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        "vllm.utils.deep_gemm.tf32_hc_prenorm_gemm",
        lambda x, fn, out, sqr_sum, splits: calls.append((x, fn, out, sqr_sum, splits)),
    )
    monkeypatch.setattr(
        mhc_warmup, "current_platform", SimpleNamespace(device_type="cpu")
    )
    kernel = mhc_warmup.HCPrenormGemmKernel()
    key = kernel.CompileKey(n=24, k=16384, n_splits=3)

    kernel.compile_many([key, key])

    ((x, fn, out, sqr_sum, splits),) = calls
    assert splits == 3
    assert x.shape == (64, 16384) and x.dtype == torch.bfloat16
    assert fn.shape == (24, 16384) and fn.dtype == torch.float32
    assert out.shape == (3, 64, 24) and out.dtype == torch.float32
    assert sqr_sum.shape == (3, 64) and sqr_sum.dtype == torch.float32


def test_identical_layer_registrations_collapse() -> None:
    registry = JitWarmupRegistry(vllm_config=None)
    with registry.activate():
        for _ in range(43):  # one per decoder layer
            mhc_warmup.HC_PRENORM_GEMM_KERNEL.register_warmup(
                max_tokens=8192,
                n=24,
                k=16384,
                num_splits=mhc_warmup.compute_mhc_pre_num_splits,
            )
    assert len(registry) == 1
