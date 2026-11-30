# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for GLM-5.3-Flash TileLang mHC L2 chunking and quant enablers."""

from __future__ import annotations

import sys
import types
from typing import Any
from unittest import mock

import pytest
import torch

import vllm.envs as envs
import vllm.model_executor.kernels.mhc.tilelang as tilelang_mhc
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutlassMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
)
from vllm.models.glm5next.common.attention import Indexer


def _install_fake_tilelang_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, int, bool]]:
    """Install deterministic CPU fakes for TileLang mHC kernels and DeepGEMM."""
    events: list[tuple[str, int, bool]] = []

    def fake_post(
        comb_res_mix: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        x: torch.Tensor,
        out: torch.Tensor,
        hc_mult: int,
        hidden_size: int,
    ) -> None:
        events.append(
            (
                "post",
                residual.shape[0],
                residual.is_contiguous()
                and out.is_contiguous()
                and x.is_contiguous()
                and comb_res_mix.is_contiguous()
                and post_layer_mix.is_contiguous(),
            )
        )
        mixed = torch.einsum("tij,tjh->tih", comb_res_mix, residual.float())
        added = mixed + post_layer_mix.unsqueeze(-1) * x.float().unsqueeze(1)
        out.copy_(added.to(out.dtype))

    def fake_gemm(
        x_2d: torch.Tensor,
        fn: torch.Tensor,
        *,
        hidden_size: int,
        hc_mult: int,
        use_tilelang_fallback: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        events.append(("gemm", x_2d.shape[0], x_2d.is_contiguous()))
        xf = x_2d.float()
        out = (xf @ fn.t()).unsqueeze(0)
        sqrsum = (xf * xf).sum(dim=-1).unsqueeze(0)
        return out, sqrsum

    def fake_big_fuse(
        gemm_out_mul: torch.Tensor,
        gemm_out_sqrsum: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        layer_input: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> None:
        events.append(
            (
                "big_fuse",
                residual.shape[0],
                residual.is_contiguous()
                and post_mix.is_contiguous()
                and comb_mix.is_contiguous()
                and layer_input.is_contiguous(),
            )
        )
        hc_mult = residual.shape[1]
        inv_rms = torch.rsqrt(
            gemm_out_sqrsum.sum(dim=0) / residual[0].numel() + rms_eps
        )
        proj = gemm_out_mul.sum(dim=0) * inv_rms.unsqueeze(-1)
        pre = (
            torch.sigmoid(proj[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult])
            + hc_pre_eps
        )
        post = (
            torch.sigmoid(
                proj[:, hc_mult : 2 * hc_mult] * hc_scale[1]
                + hc_base[hc_mult : 2 * hc_mult]
            )
            * hc_post_mult_value
        )
        comb = proj[:, 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]
        collapsed = torch.einsum("ti,tih->th", pre, residual.float())
        if norm_weight is not None:
            rms = torch.rsqrt(
                (collapsed * collapsed).mean(dim=-1, keepdim=True) + norm_eps
            )
            collapsed = collapsed * rms * norm_weight.float()
        post_mix.copy_(post)
        comb_mix.copy_(comb)
        layer_input.copy_(collapsed.to(layer_input.dtype))

    fake_mod = types.ModuleType("vllm.model_executor.kernels.mhc.tilelang_kernels")
    fake_mod._MHC_POST_TILELANG_KERNEL = fake_post  # type: ignore[attr-defined]
    fake_mod._MHC_PRE_BIG_FUSE_TILELANG_KERNEL = fake_big_fuse  # type: ignore[attr-defined]
    fake_mod._MHC_FUSED_TILELANG_KERNEL = None  # type: ignore[attr-defined]
    fake_mod.mhc_fused_post_pre_split_config = lambda *args: None  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.mhc.tilelang_kernels", fake_mod
    )
    monkeypatch.setattr(tilelang_mhc, "_hc_prenorm_gemm_outputs", fake_gemm)
    return events


def _make_mhc_inputs(
    num_tokens: int = 2500,
    hc_mult: int = 4,
    hidden_size: int = 64,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(42)
    hc_mult3 = hc_mult * (hc_mult + 2)
    return {
        "x": torch.randn(
            (num_tokens, hidden_size), generator=gen, dtype=torch.bfloat16
        ),
        "residual": torch.randn(
            (num_tokens, hc_mult, hidden_size), generator=gen, dtype=torch.bfloat16
        ),
        "post_layer_mix": torch.randn(
            (num_tokens, hc_mult, 1), generator=gen, dtype=torch.float32
        ),
        "comb_res_mix": torch.randn(
            (num_tokens, hc_mult, hc_mult), generator=gen, dtype=torch.float32
        ),
        "fn": torch.randn(
            (hc_mult3, hc_mult * hidden_size), generator=gen, dtype=torch.float32
        )
        * 0.05,
        "hc_scale": torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
        "hc_base": torch.randn((hc_mult3,), generator=gen, dtype=torch.float32) * 0.1,
        "norm_weight": torch.randn((hidden_size,), generator=gen, dtype=torch.bfloat16),
    }


def test_resolve_mhc_l2_chunk_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(envs, "VLLM_MHC_TILELANG_L2_CHUNK_TOKENS", 0)
    assert tilelang_mhc._resolve_mhc_l2_chunk_tokens(2500) is None
    assert tilelang_mhc._resolve_mhc_l2_chunk_tokens(1792, default_chunk=1792) is None
    assert tilelang_mhc._resolve_mhc_l2_chunk_tokens(2500, default_chunk=1792) == 1792

    monkeypatch.setattr(envs, "VLLM_MHC_TILELANG_L2_CHUNK_TOKENS", 1024)
    assert tilelang_mhc._resolve_mhc_l2_chunk_tokens(1024) is None
    assert tilelang_mhc._resolve_mhc_l2_chunk_tokens(2500) == 1024
    assert tilelang_mhc._resolve_mhc_l2_chunk_tokens(2500, default_chunk=1792) == 1024

    monkeypatch.setattr(envs, "VLLM_MHC_TILELANG_L2_CHUNK_TOKENS", 4096)
    assert tilelang_mhc._resolve_mhc_l2_chunk_tokens(2500, default_chunk=1792) is None


def test_mhc_pre_tilelang_l2_chunking_matches_single_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _install_fake_tilelang_kernels(monkeypatch)
    inp = _make_mhc_inputs(num_tokens=2500)

    # Default (0): single-pass execution without slicing.
    monkeypatch.setattr(envs, "VLLM_MHC_TILELANG_L2_CHUNK_TOKENS", 0)
    expected = tilelang_mhc.mhc_pre_tilelang(
        inp["residual"],
        inp["fn"],
        inp["hc_scale"],
        inp["hc_base"],
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        norm_weight=inp["norm_weight"],
        norm_eps=1e-6,
    )
    assert events == [("gemm", 2500, True), ("big_fuse", 2500, True)]

    # Opt-in chunking (1024): exact [0:1024], [1024:2048], [2048:2500] slices.
    events.clear()
    monkeypatch.setattr(envs, "VLLM_MHC_TILELANG_L2_CHUNK_TOKENS", 1024)
    chunked = tilelang_mhc.mhc_pre_tilelang(
        inp["residual"],
        inp["fn"],
        inp["hc_scale"],
        inp["hc_base"],
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        norm_weight=inp["norm_weight"],
        norm_eps=1e-6,
    )
    assert events == [
        ("gemm", 1024, True),
        ("big_fuse", 1024, True),
        ("gemm", 1024, True),
        ("big_fuse", 1024, True),
        ("gemm", 452, True),
        ("big_fuse", 452, True),
    ]
    for got, want in zip(chunked, expected, strict=True):
        assert torch.equal(got, want)

    # Override >= num_tokens: single-pass execution.
    events.clear()
    monkeypatch.setattr(envs, "VLLM_MHC_TILELANG_L2_CHUNK_TOKENS", 4096)
    single_override = tilelang_mhc.mhc_pre_tilelang(
        inp["residual"],
        inp["fn"],
        inp["hc_scale"],
        inp["hc_base"],
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        norm_weight=inp["norm_weight"],
        norm_eps=1e-6,
    )
    assert events == [("gemm", 2500, True), ("big_fuse", 2500, True)]
    for got, want in zip(single_override, expected, strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize("reuse_residual", [False, True])
def test_mhc_fused_post_pre_tilelang_l2_chunking_and_reuse_residual(
    monkeypatch: pytest.MonkeyPatch,
    reuse_residual: bool,
) -> None:
    events = _install_fake_tilelang_kernels(monkeypatch)
    inp = _make_mhc_inputs(num_tokens=2500)

    # Default (0) delegates to `_l2_token_chunk`; large default chunk -> single pass.
    monkeypatch.setattr(envs, "VLLM_MHC_TILELANG_L2_CHUNK_TOKENS", 0)
    monkeypatch.setattr(tilelang_mhc, "_l2_token_chunk", lambda dev, row_bytes: 4096)
    expected = tilelang_mhc.mhc_fused_post_pre_tilelang(
        inp["x"],
        inp["residual"],
        inp["post_layer_mix"],
        inp["comb_res_mix"],
        inp["fn"],
        inp["hc_scale"],
        inp["hc_base"],
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        norm_weight=inp["norm_weight"],
        norm_eps=1e-6,
    )
    assert events == [
        ("post", 2500, True),
        ("gemm", 2500, True),
        ("big_fuse", 2500, True),
    ]

    # Explicit VLLM_MHC_TILELANG_L2_CHUNK_TOKENS=1024 overrides `_l2_token_chunk`
    # and runs post -> gemm -> big_fuse per [0:1024], [1024:2048], [2048:2500] chunk.
    events.clear()
    monkeypatch.setattr(envs, "VLLM_MHC_TILELANG_L2_CHUNK_TOKENS", 1024)

    def _fail_l2_heuristic(*args: Any) -> int:
        raise AssertionError("_l2_token_chunk should be bypassed when env override > 0")

    monkeypatch.setattr(tilelang_mhc, "_l2_token_chunk", _fail_l2_heuristic)

    residual_arg = inp["residual"].clone()
    residual_orig = inp["residual"].clone()
    fn_impl = (
        tilelang_mhc.mhc_fused_post_pre_tilelang_reuse_residual
        if reuse_residual
        else tilelang_mhc.mhc_fused_post_pre_tilelang
    )
    actual = fn_impl(
        inp["x"],
        residual_arg,
        inp["post_layer_mix"],
        inp["comb_res_mix"],
        inp["fn"],
        inp["hc_scale"],
        inp["hc_base"],
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        norm_weight=inp["norm_weight"],
        norm_eps=1e-6,
    )
    assert events == [
        ("post", 1024, True),
        ("gemm", 1024, True),
        ("big_fuse", 1024, True),
        ("post", 1024, True),
        ("gemm", 1024, True),
        ("big_fuse", 1024, True),
        ("post", 452, True),
        ("gemm", 452, True),
        ("big_fuse", 452, True),
    ]
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)
    if reuse_residual:
        assert actual[0].data_ptr() == residual_arg.data_ptr()
    else:
        assert actual[0].data_ptr() != residual_arg.data_ptr()
        assert torch.equal(residual_arg, residual_orig)


def test_sm120_mxfp8_cutlass_can_implement_shapes() -> None:
    """KDA in_proj_qkvbfg_a has N=6416 at TP4 (N % 32 == 16); CUTLASS MXFP8
    pads N to 32 during weight processing and still rejects invalid K/N bounds."""
    with mock.patch(
        "vllm.model_executor.kernels.linear.mxfp8.flashinfer."
        "current_platform.is_device_capability_family",
        return_value=True,
    ):
        ok, reason = FlashInferCutlassMxfp8LinearKernel.can_implement(
            Mxfp8LinearLayerConfig(weight_shape=(6416, 4096))
        )
        assert ok is True and reason is None

        for bad_shape, expected_msg in (
            ((6416, 96), "K >= 128"),
            ((6416, 144), "divisible by 32"),
            ((64, 4096), "N >= 128"),
        ):
            ok, reason = FlashInferCutlassMxfp8LinearKernel.can_implement(
                Mxfp8LinearLayerConfig(weight_shape=bad_shape)
            )
            assert ok is False and reason is not None and expected_msg in reason


@pytest.mark.parametrize("target_wq_b", [True, False])
@pytest.mark.parametrize("wrap_in_fp8", [True, False])
def test_indexer_wq_b_forwards_online_quant_targets_when_quant_config_none(
    monkeypatch: pytest.MonkeyPatch,
    target_wq_b: bool,
    wrap_in_fp8: bool,
) -> None:
    """Indexer.wq_b forwards OnlineQuantizationConfig targets even when MLA
    passes quant_config=None (FP8/Quark checkpoints)."""
    target_pattern = (
        r"re:.*\.indexer\.wq_b$" if target_wq_b else r"re:.*\.self_attn\.o_proj$"
    )
    online_cfg = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={target_pattern: "fp8_per_channel"})
    )
    if wrap_in_fp8:
        vllm_qcfg: Any = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": ["model.layers.3.self_attn.indexer.wq_b"],
            }
        )
        vllm_qcfg.online_quantization_config = online_cfg
    else:
        vllm_qcfg = online_cfg

    vllm_config = types.SimpleNamespace(
        quant_config=vllm_qcfg,
        model_config=types.SimpleNamespace(max_model_len=4096),
    )
    text_config = types.SimpleNamespace(
        index_topk=2048,
        index_n_heads=16,
        index_head_dim=128,
        index_kpool=4,
        qk_rope_head_dim=0,
    )

    captured_wq_b: dict[str, Any] = {}

    class _SpyReplicatedLinear(ReplicatedLinear):
        def __init__(
            self, *args: Any, quant_config: Any = None, prefix: str = "", **kw: Any
        ):
            torch.nn.Module.__init__(self)
            captured_wq_b["quant_config"] = quant_config
            captured_wq_b["prefix"] = prefix

    wq_b_prefix = "language_model.model.layers.3.self_attn.indexer.wq_b"
    resolved = online_cfg.resolve_quant_method_cls(ReplicatedLinear, wq_b_prefix)
    if target_wq_b:
        assert resolved is not None and resolved[4] is Fp8PtpcOnlineLinearMethod
    else:
        assert resolved is None

    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention.ReplicatedLinear",
        _SpyReplicatedLinear,
    )
    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention.init_indexer_wk_weights_proj",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention.dsa_indexer_uses_fp4",
        lambda _: False,
    )
    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention.Glm5NextIndexerCache",
        lambda **k: torch.nn.Identity(),
    )
    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention.Glm5NextTailCache",
        lambda **k: torch.nn.Identity(),
    )
    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention.SparseAttnIndexerKpool",
        lambda *a, **k: torch.nn.Identity(),
    )
    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.indexer.get_max_prefill_buffer_size",
        lambda _: 4096,
    )
    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention._gather_kpool_prefill_kernel.register_warmup",
        lambda **k: None,
    )
    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention.register_low_batch_shape",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "vllm.models.glm5next.common.attention.LayerNorm",
        lambda *a, **k: torch.nn.Identity(),
    )

    Indexer(
        vllm_config=vllm_config,
        config=text_config,
        hidden_size=256,
        q_lora_rank=128,
        quant_config=None,
        cache_config=None,
        topk_indices_buffer=None,
        prefix="language_model.model.layers.3.self_attn.indexer",
    )

    assert captured_wq_b["prefix"] == wq_b_prefix
    if target_wq_b:
        assert captured_wq_b["quant_config"] is vllm_qcfg
    else:
        assert captured_wq_b["quant_config"] is None


def test_glm53_packed_modules_mapping_shared_across_causal_and_vlm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    import importlib.util

    if importlib.util.find_spec("torchvision") is None:
        # Lightweight CPU test venvs may omit torchvision required by glm4_1v.
        tv = types.ModuleType("torchvision")
        tv_transforms = types.ModuleType("torchvision.transforms")
        tv_v2 = types.ModuleType("torchvision.transforms.v2")
        tv_v2_func = types.ModuleType("torchvision.transforms.v2.functional")
        tv_io = types.ModuleType("torchvision.io")
        tv_transforms.InterpolationMode = types.SimpleNamespace(BICUBIC=3)  # type: ignore[attr-defined]
        tv_v2.InterpolationMode = tv_transforms.InterpolationMode  # type: ignore[attr-defined]
        tv_v2.functional = tv_v2_func  # type: ignore[attr-defined]
        tv_transforms.v2 = tv_v2  # type: ignore[attr-defined]
        tv.transforms = tv_transforms  # type: ignore[attr-defined]
        tv.io = tv_io  # type: ignore[attr-defined]
        for name, mod in (
            ("torchvision", tv),
            ("torchvision.transforms", tv_transforms),
            ("torchvision.transforms.v2", tv_v2),
            ("torchvision.transforms.v2.functional", tv_v2_func),
            ("torchvision.io", tv_io),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    model_mod = importlib.import_module("vllm.models.glm5next.common.model")
    assert (
        model_mod.Glm5NextForCausalLM.packed_modules_mapping
        == model_mod.Glm5NextForConditionalGeneration.packed_modules_mapping
    )
    assert set(model_mod.Glm5NextForCausalLM.packed_modules_mapping) == {
        "gate_up_proj",
        "in_proj_qkvbfg_a",
        "fused_qkv_a_proj",
        "wk_weights_proj",
        "qkv",
    }
