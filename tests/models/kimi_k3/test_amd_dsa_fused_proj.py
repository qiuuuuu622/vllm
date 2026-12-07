# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.kimi_k3.amd.dsa import (
    KimiK3DSAIndexer,
    KimiK3DSAIndexerKNorm,
    _KimiK3DSAMLAWrapper,
)


class _DummyBF16Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.quant_method = UnquantizedLinearMethod()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.05
        )
        self.bias = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.nn.functional.linear(x, self.weight), None


def _build_wrapper() -> tuple[_KimiK3DSAMLAWrapper, dict[str, torch.Tensor]]:
    hidden = 64
    q_lora = 32
    kv_lora = 16
    rope = 8
    heads = 2
    v_dim = 16
    idx_h = 4
    idx_d = 16

    indexer = KimiK3DSAIndexer.__new__(KimiK3DSAIndexer)
    nn.Module.__init__(indexer)
    indexer.wk_index = _DummyBF16Linear(hidden, idx_d)  # type: ignore[assignment]
    indexer.wv_index = _DummyBF16Linear(hidden, idx_h)  # type: ignore[assignment]
    indexer.k_index_norm = KimiK3DSAIndexerKNorm(idx_d, eps=1e-5)

    captured: dict[str, torch.Tensor] = {}

    def _indexer_call(
        hidden_states, q_c, positions, rotary_emb, precomputed_kv=None
    ):
        if precomputed_kv is not None:
            k_raw, v_out = precomputed_kv
        else:
            k_raw = indexer.wk_index(hidden_states)[0]
            v_out = indexer.wv_index(hidden_states)[0]
        captured["k"] = indexer.k_index_norm(k_raw)
        captured["v"] = v_out
        captured["q_c"] = q_c
        return torch.empty(0)

    indexer.forward = _indexer_call  # type: ignore[method-assign]

    w = _KimiK3DSAMLAWrapper.__new__(_KimiK3DSAMLAWrapper)
    nn.Module.__init__(w)
    w.hidden_size = hidden
    w.num_heads = heads
    w.qk_nope_head_dim = 8
    w.qk_rope_head_dim = rope
    w.qk_head_dim = 16
    w.v_head_dim = v_dim
    w.q_lora_rank = q_lora
    w.kv_lora_rank = kv_lora
    w.fuse_qkv_rmsnorm = False
    w.skip_topk = False
    w.is_sparse = True
    w.dcp_q_replicate = False
    w.rotary_emb = None
    w.indexer_rope_emb = None
    w.fused_qkv_a_proj = _DummyBF16Linear(  # type: ignore[assignment]
        hidden, q_lora + kv_lora + rope
    )
    w.g_proj = _DummyBF16Linear(hidden, heads * v_dim)  # type: ignore[assignment]
    w.q_b_proj = _DummyBF16Linear(q_lora, heads * 16)  # type: ignore[assignment]
    w.o_proj = _DummyBF16Linear(heads * v_dim, hidden)  # type: ignore[assignment]
    w.q_a_layernorm = nn.RMSNorm(q_lora, eps=1e-5, dtype=torch.bfloat16)
    w.kv_a_layernorm = nn.RMSNorm(kv_lora, eps=1e-5, dtype=torch.bfloat16)
    w.indexer = indexer
    w._merged_input_weight = None
    w._merged_input_splits = ()

    impl = SimpleNamespace(record_logical_topk_ready=Mock())

    class _FakeMLA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.impl = impl

        def forward(
            self, q, kv_c_normed, k_pe, output_shape, q_dcp_replicated=None
        ):
            captured["q"] = q
            captured["kv_c_normed"] = kv_c_normed
            captured["k_pe"] = k_pe
            return q.reshape(output_shape[0], -1)[:, : output_shape[1]].contiguous()

    w.mla_attn = _FakeMLA()  # type: ignore[assignment]
    return w, captured


def test_dsa_fused_input_proj_matches_unfused_and_shares_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.dsa.rocm_aiter_ops.is_enabled", lambda: True
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.dsa.envs.VLLM_BATCH_INVARIANT", False
    )

    torch.manual_seed(7)
    w, captured = _build_wrapper()
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    pos = torch.arange(8)

    # Unfused reference
    ref_out = w(pos, x, skip_o_proj=True)
    ref_cap = {k: v.clone() for k, v in captured.items()}

    # Fuse weights via process_weights_after_loading
    w.process_weights_after_loading()
    assert w._merged_input_weight is not None
    assert w._merged_input_splits == (56, 32, 16, 4)
    assert w.fused_qkv_a_proj is not None
    assert w.g_proj is not None
    assert isinstance(w.indexer, KimiK3DSAIndexer)
    merged_storage = w._merged_input_weight.untyped_storage().data_ptr()
    for sub in (
        w.fused_qkv_a_proj,
        w.g_proj,
        w.indexer.wk_index,
        w.indexer.wv_index,
    ):
        weight = getattr(sub, "weight")
        assert isinstance(weight, torch.Tensor)
        assert weight.data.untyped_storage().data_ptr() == merged_storage

    fused_out = w(pos, x, skip_o_proj=True)
    fused_cap = captured

    torch.testing.assert_close(fused_out, ref_out, atol=1e-2, rtol=1e-2)
    for key in ("q", "kv_c_normed", "k_pe", "k", "v", "q_c"):
        torch.testing.assert_close(fused_cap[key], ref_cap[key], atol=1e-2, rtol=1e-2)

    # Full o_proj path matches as well
    full_fused = w(pos, x, skip_o_proj=False)
    w._merged_input_weight = None
    full_ref = w(pos, x, skip_o_proj=False)
    torch.testing.assert_close(full_fused, full_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_dsa_strided_knorm_and_sigmoid_gate_parity() -> None:
    """Strided Triton LayerNorm and fused sigmoid gate match PyTorch refs."""
    from vllm.models.kimi_k3.amd.dsa import _apply_sigmoid_gate

    torch.manual_seed(11)
    device = torch.device("cuda")
    packed = torch.randn(16, 3808, dtype=torch.bfloat16, device=device)
    g_strided = packed[:, 2112 : 2112 + 1536]
    k_strided = packed[:, 3648 : 3648 + 128]
    attn_out = torch.randn(16, 1536, dtype=torch.bfloat16, device=device)
    assert not g_strided.is_contiguous() and not k_strided.is_contiguous()

    knorm = KimiK3DSAIndexerKNorm(128, eps=1e-5).to(device)
    knorm.weight.data.normal_(1.0, 0.2)
    knorm.bias.data.normal_(0.0, 0.1)
    k_fused = knorm(k_strided)
    k_ref = knorm(k_strided.contiguous())
    torch.testing.assert_close(k_fused, k_ref, atol=2e-2, rtol=2e-2)

    y_fused = _apply_sigmoid_gate(attn_out, g_strided)
    y_ref = attn_out * g_strided.contiguous().sigmoid()
    torch.testing.assert_close(y_fused, y_ref, atol=2e-2, rtol=2e-2)
