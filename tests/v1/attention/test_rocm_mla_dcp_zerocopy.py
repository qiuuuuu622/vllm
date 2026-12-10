# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Targeted tests for the ROCm block-diag MLA BMM."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.attention import mla_attention as mla_mod
from vllm.model_executor.layers.attention.mla_projection import rocm as rocm_mod
from vllm.platforms import current_platform

# ---------------------------------------------------------------------------
# Item 2B: Block-diagonal W_UK_T_cat eliminating strided q_pe copy
# ---------------------------------------------------------------------------


def _make_mla_for_prep(
    w_uk_t: torch.Tensor,
    *,
    rope_dim: int = 64,
    dcp_world_size: int = 8,
    build_cat: bool = True,
) -> mla_mod.MLAAttention:
    attn = mla_mod.MLAAttention.__new__(mla_mod.MLAAttention)
    torch.nn.Module.__init__(attn)
    n, p, lora = w_uk_t.shape
    attn.num_heads = n
    attn.qk_nope_head_dim = p
    attn.qk_rope_head_dim = rope_dim
    attn.kv_lora_rank = lora
    attn.kv_cache_dtype = "fp8_ds_mla"
    attn.q_pad_num_heads = None
    attn.dcp_q_replicate = False
    attn.use_pcp = False
    attn.is_aiter_triton_fp4_bmm_enabled = False
    attn.is_aiter_triton_fp8_bmm_enabled = False
    attn.is_amx_bmm_enabled = False
    attn.W_UK_T = torch.nn.Parameter(w_uk_t, requires_grad=False)
    attn.W_UK_T_dcp_qrep = None
    attn.W_UK_T_cat = None
    attn.projection = rocm_mod.RocmBf16Projection()
    attn._apply_lora_projection = lambda *_a, **_k: None  # type: ignore[method-assign]
    attn.impl = SimpleNamespace(  # type: ignore[assignment]
        dcp_world_size=dcp_world_size,
        pcp_world_size=1,
        supports_quant_query_input=False,
    )
    attn.dcp_manager = SimpleNamespace(  # type: ignore[assignment]
        query_gather=lambda q: q,
    )
    if build_cat:
        rocm_mod._refill_w_uk_t_cat(attn, w_uk_t)
    return attn


def test_2b_build_and_refill_w_uk_t_cat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mla_mod.current_platform, "is_rocm", lambda: True)
    w_uk = torch.randn(512, 12, 128, dtype=torch.bfloat16)
    w_uk_t = w_uk.permute(1, 2, 0)
    attn = _make_mla_for_prep(w_uk_t, rope_dim=64, dcp_world_size=8, build_cat=True)

    assert attn.W_UK_T_cat is not None
    assert attn.W_UK_T_cat.shape == (12, 192, 576)
    assert attn.W_UK_T_cat.stride(1) == 1  # K-contiguous Bljk layout
    assert "W_UK_T_cat" not in dict(attn.named_parameters())
    assert "W_UK_T_cat" not in dict(attn.named_buffers())
    assert torch.equal(attn.W_UK_T_cat[:, :128, :512], w_uk_t)
    assert torch.equal(
        attn.W_UK_T_cat[:, 128:, 512:],
        torch.eye(64, dtype=torch.bfloat16).unsqueeze(0).expand(12, -1, -1),
    )
    assert (attn.W_UK_T_cat[:, :128, 512:] == 0).all()
    assert (attn.W_UK_T_cat[:, 128:, :512] == 0).all()

    # Weight reload must preserve tensor data_ptr in place for CUDA graphs.
    orig_ptr = attn.W_UK_T_cat.data_ptr()
    w_uk_t2 = torch.randn(512, 12, 128, dtype=torch.bfloat16).permute(1, 2, 0)
    rocm_mod._refill_w_uk_t_cat(attn, w_uk_t2)
    assert attn.W_UK_T_cat is not None
    assert attn.W_UK_T_cat.data_ptr() == orig_ptr
    assert torch.equal(attn.W_UK_T_cat[:, :128, :512], w_uk_t2)

    # Non-ROCm disables W_UK_T_cat.
    monkeypatch.setattr(mla_mod.current_platform, "is_rocm", lambda: False)
    rocm_mod._refill_w_uk_t_cat(attn, w_uk_t2)
    assert attn.W_UK_T_cat is None


def test_2b_prepare_mqa_query_gpu_bit_exact_and_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not (current_platform.is_rocm() and torch.cuda.is_available()):
        pytest.skip("Requires ROCm GPU")

    device = torch.device("cuda")
    torch.manual_seed(11)
    w_uk_t = torch.randn(512, 12, 128, device=device, dtype=torch.bfloat16).permute(
        1, 2, 0
    )
    attn_cat = _make_mla_for_prep(w_uk_t, rope_dim=64, dcp_world_size=8, build_cat=True)
    attn_ref = _make_mla_for_prep(
        w_uk_t, rope_dim=64, dcp_world_size=8, build_cat=False
    )
    assert attn_cat.W_UK_T_cat is not None
    assert attn_ref.W_UK_T_cat is None

    for b in (1, 7, 16, 64, 128, 256, 512, 2048):
        q = torch.randn(b, 12, 192, device=device, dtype=torch.bfloat16)
        got = attn_cat._prepare_mqa_query(q, qrep_decode=False, gather_dcp_query=False)
        ref = attn_ref._prepare_mqa_query(q, qrep_decode=False, gather_dcp_query=False)
        assert isinstance(got, torch.Tensor) and isinstance(ref, torch.Tensor)
        assert torch.equal(got, ref), f"B={b}: max diff={(got - ref).abs().max()}"

    # Above B=2048, dispatch must fall back to W_UK_T (512-wide) + copy_.
    seen_weight_shapes: list[tuple[int, ...]] = []
    real_bmm = rocm_mod.mla_bmm

    def spy_bmm(a, w, out=None):
        seen_weight_shapes.append(tuple(w.shape))
        return real_bmm(a, w, out=out)

    monkeypatch.setattr(rocm_mod, "mla_bmm", spy_bmm)
    q_small = torch.randn(128, 12, 192, device=device, dtype=torch.bfloat16)
    attn_cat._prepare_mqa_query(q_small, qrep_decode=False, gather_dcp_query=False)
    assert seen_weight_shapes == [(12, 192, 576)]

    seen_weight_shapes.clear()
    q_big = torch.randn(2049, 12, 192, device=device, dtype=torch.bfloat16)
    attn_cat._prepare_mqa_query(q_big, qrep_decode=False, gather_dcp_query=False)
    assert seen_weight_shapes == [(12, 128, 512)]
