# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Targeted tests for ROCm block-diag MLA BMM and FlyDSL DCP mailbox."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.attention import mla_attention as mla_mod
from vllm.model_executor.layers.attention.mla_projection import rocm as rocm_mod
from vllm.platforms import current_platform
from vllm.v1.attention.ops import dcp as dcp_mod
from vllm.v1.attention.ops import rocm_dcp_mailbox as mb_mod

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


# ---------------------------------------------------------------------------
# Item 2C: ROCm FlyDSL DCP mailbox combine
# ---------------------------------------------------------------------------


def test_2c_rocm_dcp_mailbox_guards_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires GPU")

    device = torch.device("cuda")
    fake_ws = SimpleNamespace(max_tokens=184, peers=object(), close=Mock())
    combine_calls: list[dict] = []

    def fake_combine(
        ws,
        out,
        lse,
        *,
        return_lse=False,
        base_e=True,
        seq_lens=None,
        query_start_loc=None,
        res=None,
    ):
        combine_calls.append(
            dict(
                shape=tuple(out.shape),
                lse_dtype=lse.dtype,
                has_seq_lens=seq_lens is not None,
                return_lse=return_lse,
                base_e=base_e,
                res=res,
            )
        )
        out_res = (
            res
            if res is not None
            else torch.zeros(
                (out.shape[0], out.shape[1] // 8, out.shape[2]),
                device=out.device,
                dtype=out.dtype,
            )
        )
        if return_lse:
            return out_res, torch.zeros(
                (out.shape[0], out.shape[1] // 8),
                device=out.device,
                dtype=torch.float32,
            )
        return out_res

    monkeypatch.setattr(mb_mod, "_import_dcp_mailbox", lambda: (Mock(), fake_combine))
    monkeypatch.setattr(
        mb_mod, "get_rocm_dcp_mailbox_workspace", lambda *_a, **_k: fake_ws
    )

    group = SimpleNamespace(world_size=8, rank_in_group=0, unique_name="dcp:0")

    # 1. Standard C=32 v_first shape (B=128, H=96, D=128, seqs=32) -> fused mask.
    out = torch.randn(128, 96, 128, device=device, dtype=torch.bfloat16)
    lse = torch.randn(128, 96, device=device, dtype=torch.float32)
    qsl = torch.arange(0, 33, device=device, dtype=torch.int32) * 4
    seq_lens = torch.ones(32, device=device, dtype=torch.int32) * 8
    res_buf = torch.empty(128, 12, 128, device=device, dtype=torch.bfloat16)

    got = mb_mod.try_rocm_dcp_mailbox_combine(
        out,
        lse,
        group,  # type: ignore[arg-type]
        return_lse=False,
        is_lse_base_on_e=True,
        seq_lens=seq_lens,
        query_start_loc=qsl,
        out=res_buf,
        has_mask=True,
        mask_fn=dcp_mod.mask_dcp_empty_shards_,
    )
    assert got is res_buf
    assert len(combine_calls) == 1
    assert combine_calls[0]["has_seq_lens"] is True

    # 2. B=192 with D=128 exceeds small-dim cap (184) -> returns None (fallback).
    out_192 = torch.randn(192, 96, 128, device=device, dtype=torch.bfloat16)
    lse_192 = torch.randn(192, 96, device=device, dtype=torch.float32)
    assert (
        mb_mod.try_rocm_dcp_mailbox_combine(
            out_192,
            lse_192,
            group,  # type: ignore[arg-type]
            return_lse=False,
            is_lse_base_on_e=True,
            seq_lens=None,
            query_start_loc=None,
            out=None,
            has_mask=False,
            mask_fn=dcp_mod.mask_dcp_empty_shards_,
        )
        is None
    )

    # 3. seqs > 64 pre-masks a cloned lse and calls mailbox with seq_lens=None.
    combine_calls.clear()
    lse_before = lse.clone()
    qsl_big = torch.arange(0, 81, device=device, dtype=torch.int32)
    seq_big = torch.ones(80, device=device, dtype=torch.int32)
    seq_big[0] = 0
    mb_mod.try_rocm_dcp_mailbox_combine(
        out,
        lse,
        group,  # type: ignore[arg-type]
        return_lse=False,
        is_lse_base_on_e=True,
        seq_lens=seq_big,
        query_start_loc=qsl_big,
        out=None,
        has_mask=True,
        mask_fn=dcp_mod.mask_dcp_empty_shards_,
    )
    assert combine_calls[0]["has_seq_lens"] is False
    assert torch.equal(lse, lse_before)  # Caller tensor not mutated.

    # 4. Empty seq_lens (seqs == 0) fills -inf and passes seq_lens=None.
    combine_calls.clear()
    qsl_empty = torch.zeros(1, device=device, dtype=torch.int32)
    seq_empty = torch.empty(0, device=device, dtype=torch.int32)
    mb_mod.try_rocm_dcp_mailbox_combine(
        out,
        lse,
        group,  # type: ignore[arg-type]
        return_lse=False,
        is_lse_base_on_e=True,
        seq_lens=seq_empty,
        query_start_loc=qsl_empty,
        out=None,
        has_mask=True,
        mask_fn=dcp_mod.mask_dcp_empty_shards_,
    )
    assert combine_calls[0]["has_seq_lens"] is False

    # 5. FP16 input -> returns None (mailbox is BF16-only).
    assert (
        mb_mod.try_rocm_dcp_mailbox_combine(
            out.to(torch.float16),
            lse,
            group,  # type: ignore[arg-type]
            return_lse=False,
            is_lse_base_on_e=True,
            seq_lens=None,
            query_start_loc=None,
            out=None,
            has_mask=False,
            mask_fn=dcp_mod.mask_dcp_empty_shards_,
        )
        is None
    )


def test_2c_workspace_never_allocates_during_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mb_mod.close_rocm_dcp_mailbox_workspaces("test_cap_group")
    ctor = Mock()
    monkeypatch.setattr(mb_mod, "_import_dcp_mailbox", lambda: (ctor, Mock()))
    monkeypatch.setattr(mb_mod, "is_rocm_dcp_mailbox_topology", lambda *_a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    group = SimpleNamespace(world_size=8, rank_in_group=0, unique_name="test_cap_group")
    ws = mb_mod.get_rocm_dcp_mailbox_workspace(
        group, torch.device("cuda:0"), heads_per_rank=12, head_dim=128, max_tokens=184
    )
    assert ws is None
    ctor.assert_not_called()


def test_2c_dcp_a2a_lse_reduce_routes_to_mailbox_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires GPU")

    device = torch.device("cuda")
    sentinel = torch.ones(16, 12, 128, device=device, dtype=torch.bfloat16)
    mb_calls: list[int] = []

    def fake_try_mailbox(cp_attn_out, *_a, **_k):
        mb_calls.append(cp_attn_out.shape[0])
        return sentinel if cp_attn_out.shape[0] <= 184 else None

    a2a_mock = Mock(side_effect=AssertionError("should not call dist.all_to_all"))
    monkeypatch.setattr(dcp_mod, "try_rocm_dcp_mailbox_combine", fake_try_mailbox)
    monkeypatch.setattr(dcp_mod.dist, "all_to_all_single", a2a_mock)

    group = SimpleNamespace(
        world_size=8, rank_in_group=0, device_group=object(), unique_name="dcp:0"
    )
    out = torch.randn(16, 96, 128, device=device, dtype=torch.bfloat16)
    lse = torch.randn(16, 96, device=device, dtype=torch.float32)

    got = dcp_mod.dcp_a2a_lse_reduce(out, lse, group)  # type: ignore[arg-type]
    assert got is sentinel
    assert mb_calls == [16]
    a2a_mock.assert_not_called()

    # Fallback triggers when mailbox returns None (B=192 > 184).
    called_a2a = False

    def fake_a2a(recv, send, group=None, async_op=False):
        nonlocal called_a2a
        called_a2a = True
        recv.copy_(send)
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(dcp_mod.dist, "all_to_all_single", fake_a2a)
    out_big = torch.randn(192, 96, 128, device=device, dtype=torch.bfloat16)
    lse_big = torch.randn(192, 96, device=device, dtype=torch.float32)
    res_big = dcp_mod.dcp_a2a_lse_reduce(
        out_big,
        lse_big,
        group,  # type: ignore[arg-type]
    )
    assert called_a2a is True
    assert isinstance(res_big, torch.Tensor)
    assert res_big.shape == (192, 12, 128)
