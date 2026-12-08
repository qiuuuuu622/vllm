# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for unified Kimi-K3.1 ROCm amd_kernels integration."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config.kernel import AmdKernelsConfig, KernelConfig
from vllm.models.kimi_k3.amd import akr_config, akr_lmhead, akr_sampling
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def test_amd_kernels_config_compile_factors_and_routes() -> None:
    cfg_default = AmdKernelsConfig()
    assert cfg_default.enabled is True
    assert cfg_default.disabled_routes == []
    factors = cfg_default.compile_factors()
    assert factors["enabled"] is True
    assert factors["disabled_routes"] == []
    assert isinstance(factors["installed"], bool)

    cfg_custom = AmdKernelsConfig(
        enabled=True,
        disabled_routes=["draft", "indexer"],
    )
    custom_factors = cfg_custom.compile_factors()
    assert custom_factors["disabled_routes"] == ["draft", "indexer"]

    kc = KernelConfig(amd_kernels=cfg_custom)
    assert kc.amd_kernels.enabled is True
    assert kc.amd_kernels.disabled_routes == ["draft", "indexer"]


def test_akr_config_unavailable_without_k31_submodule() -> None:
    with (
        patch("vllm.platforms.current_platform.is_rocm", return_value=True),
        patch("vllm.platforms.rocm.on_gfx950", return_value=True),
        patch("importlib.util.find_spec", return_value=None),
    ):
        assert akr_config._available() is False


def test_akr_lmhead_falls_back_above_max_rows() -> None:
    lm_head = SimpleNamespace(weight=torch.zeros(16, 8, dtype=torch.bfloat16))
    fake_ex = SimpleNamespace(max_rows=256)
    saved = dict(akr_lmhead._state)
    try:
        akr_lmhead._state["target"] = fake_ex
        too_many = torch.zeros(260, 8, dtype=torch.bfloat16)
        assert akr_lmhead.logits("target", lm_head, too_many) is None
        empty = torch.zeros(0, 8, dtype=torch.bfloat16)
        assert akr_lmhead.logits("target", lm_head, empty) is None
    finally:
        akr_lmhead._state.clear()
        akr_lmhead._state.update(saved)


def test_akr_sampling_guards_vocab_sharded_and_narrow_k_ladder() -> None:
    sharded_spec = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(markov_head=object())),
        _draft_topk=None,
        use_confidence_head=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        use_fp64_gumbel=False,
        _d2t_scatter_index=None,
        draft_logits=SimpleNamespace(vocab_sharded=True),
    )
    reason = akr_sampling._markov_reason(sharded_spec)
    assert reason is not None and "vocab-sharded" in reason

    narrow_spec = SimpleNamespace(
        _akr_markov=(None, None, None, 16),
        num_speculative_steps=4,
        num_draft_steps=2,
    )
    assert akr_sampling.markov_sequential(narrow_spec, 1, torch.zeros(2, 16)) is False


def test_flydsl_swa_gqa_backend_registered() -> None:
    entry = AttentionBackendEnum.KIMI_K3_FLYDSL_SWA_GQA
    assert entry.get_path() == (
        "vllm.models.kimi_k3.amd.flydsl_swa_gqa_attn.KimiK3FlyDSLSwaGqaBackend"
    )


def test_rocm_cudagraph_warmup_breakpoints_and_stream_hook() -> None:
    from vllm.models.kimi_k3.amd.dsa import KimiK3DSAAttention
    from vllm.models.kimi_k3.amd.linear import KimiMoE
    from vllm.platforms.interface import Platform
    from vllm.platforms.rocm import RocmPlatform
    from vllm.v1.worker.gpu.cudagraph_regimes import (
        CudagraphPreCapturePlanner,
        DispatchBreakpointProvider,
    )

    dummy_moe = SimpleNamespace(_akr_state=None)
    moe_bps = KimiMoE.cudagraph_warmup_breakpoints(dummy_moe)  # type: ignore[arg-type]
    assert 64 in moe_bps
    assert 160 in moe_bps
    assert 192 in moe_bps
    assert KimiMoE.cudagraph_pre_capture_key(dummy_moe) == "kimi_k3_akr_moe"  # type: ignore[arg-type]
    assert issubclass(KimiMoE, DispatchBreakpointProvider)
    assert issubclass(KimiMoE, CudagraphPreCapturePlanner)

    dummy_dsa = SimpleNamespace()
    dsa_bps = KimiK3DSAAttention.cudagraph_warmup_breakpoints(dummy_dsa)  # type: ignore[arg-type]
    assert dsa_bps == (42, 85, 128, 215, 256)
    assert issubclass(KimiK3DSAAttention, DispatchBreakpointProvider)

    assert Platform.prepare_cudagraph_streams(torch.device("cpu"), ()) is None
    assert RocmPlatform.prepare_cudagraph_streams(torch.device("cpu"), ()) is None


def test_rocm_sparse_mla_skips_dcp_overlap_when_dsa_multistream_pending() -> None:
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
    )
    from vllm.v1.worker.gpu.cudagraph_regimes import CudagraphPreCapturePlanner

    assert issubclass(ROCMAiterMLASparseImpl, CudagraphPreCapturePlanner)
    fake_impl = SimpleNamespace(
        _dsa_ms_state=SimpleNamespace(pending=(object(), object(), 16)),
        use_hisparse=False,
        dcp_world_size=8,
        topk_indices_buffer=torch.zeros(32, 16, dtype=torch.int32),
        dcp_scores=torch.zeros(32, 16, dtype=torch.float32),
        _dcp_scores_prefill_state=None,
    )
    fake_md = SimpleNamespace(num_prefills=0)
    assert (
        ROCMAiterMLASparseImpl.can_overlap_dcp_scores(fake_impl, fake_md, 16) is False  # type: ignore[arg-type]
    )
