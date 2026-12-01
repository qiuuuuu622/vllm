# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch and contract tests for DeepseekV32 eager FP8 activation fusions."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.fusion.fused_act_quant as faq_mod
import vllm.model_executor.models.deepseek_v2 as ds2_mod
import vllm.models.deepseek_v32.attention as v32_attn_mod
import vllm.models.deepseek_v32.nvidia.model as v32_model_mod
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.models.common.ops.fp8_token_quant import FP8_E4M3_MIN_SCALE


def _make_qa(x: torch.Tensor) -> QuantizedActivation:
    return QuantizedActivation(
        data=torch.zeros(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
        scale=torch.full(
            (x.shape[0], 1), FP8_E4M3_MIN_SCALE, dtype=torch.float32, device=x.device
        ),
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kFp8DynamicTokenSym,
    )


class _DummyLinear(torch.nn.Module):
    def __init__(
        self,
        out_dim: int,
        *,
        fp8: bool = True,
        requires_unquantized: bool = False,
        input_is_parallel: bool = True,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.requires_unquantized_input = requires_unquantized
        self.input_is_parallel = input_is_parallel
        if fp8:
            self._input_quant_key = kFp8DynamicTokenSym
        self.seen: list[torch.Tensor | QuantizedActivation] = []

    def forward(self, x: torch.Tensor | QuantizedActivation):
        self.seen.append(x)
        if isinstance(x, QuantizedActivation):
            rows, dtype, dev = x.orig_shape[0], x.orig_dtype, x.data.device
        else:
            rows, dtype, dev = x.shape[0], x.dtype, x.device
        return torch.ones((rows, self.out_dim), dtype=dtype, device=dev), None


def test_deepseek_v2_mlp_prequant_and_act_quant(monkeypatch):
    """DeepseekV2MLP consumes prequant per ubatch and delegates act+quant."""
    mlp = object.__new__(ds2_mod.DeepseekV2MLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj = _DummyLinear(16, fp8=True)
    mlp.down_proj = _DummyLinear(8, fp8=True)
    mlp.act_fn = SiluAndMul()
    mlp._prequant = None

    act_calls: list[tuple[torch.nn.Module, torch.Tensor, torch.nn.Module]] = []

    def _fake_maybe(act_fn, x, linear):
        act_calls.append((act_fn, x, linear))
        return _make_qa(torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype))

    monkeypatch.setattr(ds2_mod, "maybe_fused_act_quant", _fake_maybe)

    uid = [0]
    monkeypatch.setattr(ds2_mod, "dbo_current_ubatch_id", lambda: uid[0])

    x0 = torch.randn(4, 8, dtype=torch.bfloat16)
    x0_other = x0.clone()
    x1 = torch.randn(4, 8, dtype=torch.bfloat16)
    qa0 = _make_qa(x0)
    qa1 = _make_qa(x1)

    uid[0] = 0
    mlp.set_prequant(x0, qa0)
    uid[0] = 1
    mlp.set_prequant(x1, qa1)

    # Ubatch 1 gets qa1 without disturbing ubatch 0's pending qa0.
    mlp(x1)
    assert mlp.gate_up_proj.seen[-1] is qa1
    assert isinstance(mlp.down_proj.seen[-1], QuantizedActivation)
    assert len(act_calls) == 1

    # Ubatch 0 still consumes its own qa0, and a second call uses plain x0.
    uid[0] = 0
    mlp(x0)
    assert mlp.gate_up_proj.seen[-1] is qa0
    mlp(x0)
    assert mlp.gate_up_proj.seen[-1] is x0

    # Mismatched tensor ignores prequant and clears the slot.
    mlp.set_prequant(x0, qa0)
    mlp(x0_other)
    assert isinstance(mlp.gate_up_proj.seen[-1], torch.Tensor)
    mlp(x0)
    assert mlp.gate_up_proj.seen[-1] is x0


def test_fused_act_quant_support_guards(monkeypatch):
    """Support predicate checks LoRA, scale_ub, input_is_parallel, batch invariance."""
    act = SiluAndMul()
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    linear = _DummyLinear(16, fp8=True)

    monkeypatch.setattr(faq_mod, "HAS_TRITON", True)
    monkeypatch.setattr(faq_mod, "consumer_quant_fp8_uses_cuda", lambda _: True)
    monkeypatch.setattr(faq_mod.envs, "VLLM_BATCH_INVARIANT", False)

    # CPU tensor is rejected by x.is_cuda.
    assert not faq_mod._silu_and_mul_fp8_dynamic_token_supported(act, x, linear)

    # LoRA hides key in maybe_fused_act_quant via requires_unquantized_input.
    lora_lin = _DummyLinear(16, fp8=True, requires_unquantized=True)
    res = faq_mod.maybe_fused_act_quant(act, x, lora_lin)
    assert isinstance(res, torch.Tensor)

    # input_is_parallel=False or input_scale_ub disables dynamic token fusion.
    linear_non_par = _DummyLinear(16, fp8=True, input_is_parallel=False)
    assert not faq_mod._silu_and_mul_fp8_dynamic_token_supported(act, x, linear_non_par)
    linear.input_scale_ub = torch.tensor([1.0])
    assert not faq_mod._silu_and_mul_fp8_dynamic_token_supported(act, x, linear)


@pytest.mark.parametrize("skip_topk", [False, True])
@pytest.mark.parametrize("use_sp", [False, True])
def test_decoder_layer_input_and_post_norm_fusion(monkeypatch, skip_topk, use_sp):
    """DeepseekV32DecoderLayer fuses input & post norms and clears prequant safely."""
    layer = object.__new__(v32_model_mod.DeepseekV32DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.hidden_size = 16
    layer.use_sequence_parallel = use_sp
    layer.input_layernorm = RMSNorm(16)
    layer.post_attention_layernorm = RMSNorm(16)

    attn_calls: list[tuple[object, object]] = []
    attn = object.__new__(v32_attn_mod.DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.fused_qkv_a_proj = _DummyLinear(24, fp8=True)
    attn.indexer = SimpleNamespace(wk_weights_proj=_DummyLinear(8, fp8=False))
    attn.skip_topk = skip_topk

    def _attn_forward(positions, hidden_states, hidden_states_quant=None):
        attn_calls.append((hidden_states, hidden_states_quant))
        rows = (
            hidden_states.orig_shape[0]
            if isinstance(hidden_states, QuantizedActivation)
            else hidden_states.shape[0]
        )
        return torch.ones((rows, 16), dtype=torch.bfloat16)

    attn.forward = _attn_forward  # type: ignore[method-assign]
    layer.self_attn = attn

    shared = object.__new__(ds2_mod.DeepseekV2MLP)
    torch.nn.Module.__init__(shared)
    shared.gate_up_proj = _DummyLinear(32, fp8=True)
    shared.down_proj = _DummyLinear(16, fp8=True)
    shared.act_fn = SiluAndMul()
    shared._prequant = None

    moe = object.__new__(ds2_mod.DeepseekV2MoE)
    torch.nn.Module.__init__(moe)
    moe.shared_experts = shared
    moe_seen: list[object] = []

    def _moe_forward(x, already_sequence_parallel=False):
        moe_seen.append((x, already_sequence_parallel))
        return shared(x)

    moe.forward = _moe_forward  # type: ignore[method-assign]
    layer.mlp = moe

    norm_calls: list[tuple[bool, bool]] = []

    def _fake_add_norm(x, residual, weight, eps, write_y=True):
        norm_calls.append((residual is not None, write_y))
        res_out = x if residual is None else residual
        y = torch.ones_like(x) if write_y else None
        return y, res_out, _make_qa(x)

    def _fake_ar_norm(x, residual, norm, write_y=True):
        return _fake_add_norm(x, residual, norm.weight, norm.variance_epsilon, write_y)

    monkeypatch.setattr(v32_model_mod, "can_fused_rms_norm_fp8_quant", lambda *a: True)
    monkeypatch.setattr(v32_model_mod, "fused_add_rms_norm_fp8_quant", _fake_add_norm)
    monkeypatch.setattr(
        v32_model_mod, "fused_allreduce_rms_norm_fp8_quant", _fake_ar_norm
    )
    monkeypatch.setattr(v32_model_mod, "sp_reduce_scatter", lambda x: x)

    positions = torch.arange(4, dtype=torch.long)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    residual = torch.randn(4, 16, dtype=torch.bfloat16)
    out, _ = layer(positions, x, residual)
    assert out.shape == (4, 16)

    # input_layernorm skips BF16 y when skip_topk=True; post_attention_layernorm
    # always writes BF16 y for MoE router/experts and hands FP8 qa to shared_experts.
    assert norm_calls == [(True, not skip_topk), (True, True)]
    if skip_topk:
        assert isinstance(attn_calls[0][0], QuantizedActivation)
        assert attn_calls[0][1] is None
    else:
        assert isinstance(attn_calls[0][0], torch.Tensor)
        assert isinstance(attn_calls[0][1], QuantizedActivation)
    assert isinstance(shared.gate_up_proj.seen[-1], QuantizedActivation)
    assert shared._prequant is not None and shared._prequant[0] is None


def test_attention_shared_q_c_and_dcp_o_proj_fp8(monkeypatch):
    """DeepseekV32Attention shares q_c QuantizedActivation and routes DCP FP8 o_proj."""
    attn = object.__new__(v32_attn_mod.DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.layer_name = "layer0"
    attn.q_lora_rank = 16
    attn.kv_lora_rank = 8
    attn.qk_nope_head_dim = 4
    attn.qk_rope_head_dim = 4
    attn.qk_head_dim = 8
    attn.v_head_dim = 8
    attn.num_local_heads = 2
    attn.dcp_q_replicate = False
    attn.sequence_parallel_moe = False
    attn.skip_topk = False
    attn.use_pcp = False
    attn._fp8_query = False
    attn._fp8_kv_needs_view = False
    attn._fuse_mla_cache_write = True
    attn._index_rope_interleave = False
    attn._k_scale = None
    attn._q_scale = None
    attn._k_scale_float = 1.0
    attn._dense_mha_metadata_layer_name = ""
    attn.kv_cache_dtype = "auto"
    attn.kv_cache = torch.empty(0)
    attn.W_UK_T = torch.ones((2, 4, 8), dtype=torch.bfloat16)
    attn.W_UV_dcp = torch.ones((4, 8, 8), dtype=torch.bfloat16)
    attn.topk_indices_buffer = torch.zeros((8, 4), dtype=torch.int32)
    attn.fused_qkv_a_proj = _DummyLinear(28, fp8=True)
    attn.q_a_layernorm = RMSNorm(16)
    attn.kv_a_layernorm = RMSNorm(8)
    attn.q_b_proj = _DummyLinear(16, fp8=True)
    attn.o_proj = _DummyLinear(16, fp8=True)
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((16, 4)))
    attn.indexer_rope_emb = SimpleNamespace(cos_sin_cache=torch.ones((16, 4)))
    attn.indexer = SimpleNamespace(
        head_dim=8,
        n_head=2,
        softmax_scale=1.0,
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=4,
        max_model_len=64,
        max_total_seq_len=64,
        wk_weights_proj=_DummyLinear(10, fp8=False),
        wq_b=_DummyLinear(16, fp8=True),
        k_norm=SimpleNamespace(weight=torch.ones(8), bias=torch.zeros(8), eps=1e-6),
        k_cache=SimpleNamespace(
            prefix="idx0", kv_cache=torch.empty(0), uses_shuffled_layout=False
        ),
        indexer_op=SimpleNamespace(topk_backend="auto", logits_dtype=torch.float32),
    )

    v_up_calls: list[dict[str, object]] = []

    def _fake_v_up_proj_combine(
        attn_out, lse, w_uv, out, seq_lens=None, query_start_loc=None, out_fp8=None
    ):
        v_up_calls.append({"out": out, "out_fp8": out_fp8})
        return None

    attn.dcp_manager = SimpleNamespace(
        group=SimpleNamespace(rank_in_group=0),
        v_first_int8_rs=SimpleNamespace(max_tokens=16),
        v_up_proj_combine=_fake_v_up_proj_combine,
        query_gather=lambda q: q,
    )
    attn._vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=2, cp_kv_cache_interleave_size=1
        )
    )
    attn.impl = SimpleNamespace(
        dcp_world_size=2,
        pcp_world_size=1,
        prepare_for_batch=lambda _m: None,
        record_logical_topk_ready=lambda: None,
        forward_mqa=lambda q, kv, m, layer: (
            torch.ones((q.shape[0], 4, 8), dtype=torch.bfloat16),
            torch.zeros((q.shape[0], 4), dtype=torch.float32),
        ),
    )
    attn._use_sparse_mha = lambda _m: False  # type: ignore[method-assign]

    norm_rope_kwargs: list[dict[str, object]] = []

    def _fake_norm_rope(*args, **kwargs):
        norm_rope_kwargs.append(kwargs)
        return None if not kwargs.get("write_q_c_out", True) else args[1]

    def _fake_fused_q(pos, q_pe, *a, q_pe_out=None, **k):
        return (
            torch.zeros((pos.shape[0], 2, 8), dtype=torch.float8_e4m3fn),
            torch.ones((pos.shape[0], 2), dtype=torch.float32),
            q_pe_out,
        )

    @contextmanager
    def _noop_slot(*_a, **_k):
        yield

    meta = SimpleNamespace(num_actual_tokens=4, shardq=None, dcp_prefill_gather=None)
    fwd_ctx = SimpleNamespace(
        slot_mapping={}, attn_metadata={"layer0": meta}, cudagraph_runtime_mode=None
    )
    monkeypatch.setattr(v32_attn_mod, "get_forward_context", lambda: fwd_ctx)
    monkeypatch.setattr(
        v32_attn_mod,
        "get_attention_context",
        lambda _n: (meta, attn, torch.empty(0), None),
    )
    monkeypatch.setattr(v32_attn_mod, "fused_norm_rope", _fake_norm_rope)
    monkeypatch.setattr(v32_attn_mod, "fused_q", _fake_fused_q)
    monkeypatch.setattr(v32_attn_mod, "sparse_attn_indexer", lambda *a, **k: None)
    monkeypatch.setattr(v32_attn_mod, "dbo_handoff_slot", _noop_slot)
    monkeypatch.setattr(
        v32_attn_mod, "can_pdl_fp8_token_quant", lambda consumer, dim: True
    )
    monkeypatch.setattr(
        v32_attn_mod.current_platform, "has_device_capability", lambda cap: True
    )
    # Bypass CUDA check on CPU test tensors for q_c_can_fp8.
    orig_is_cuda = torch.Tensor.is_cuda

    # Exercise Site (a), (c), and (d) directly by testing _use_fused_dcp_o_proj_fp8
    # and the shared QuantizedActivation plumbing with CUDA-capability mocked.
    assert attn._use_fused_dcp_o_proj_fp8(4, torch.bfloat16)
    assert not attn._use_fused_dcp_o_proj_fp8(32, torch.bfloat16)

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    qa = _make_qa(x)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    try:
        out = attn.forward(torch.arange(4), x, hidden_states_quant=qa)
    finally:
        monkeypatch.setattr(torch.Tensor, "is_cuda", orig_is_cuda)

    assert out.shape == (4, 16)
    assert attn.indexer is not None
    # Site (a): fused_qkv_a_proj consumed qa, wk_weights_proj consumed BF16 x.
    assert attn.fused_qkv_a_proj.seen[-1] is qa
    assert attn.indexer.wk_weights_proj.seen[-1] is x
    # Site (d): fused_norm_rope skipped BF16 q_c write; q_b_proj and wq_b shared 1 qa.
    assert norm_rope_kwargs[-1]["write_q_c_out"] is False
    assert isinstance(attn.q_b_proj.seen[-1], QuantizedActivation)
    assert attn.q_b_proj.seen[-1] is attn.indexer.wq_b.seen[-1]
    # Site (c): v_up_proj_combine received out=None + out_fp8; o_proj received qa.
    assert v_up_calls[-1]["out"] is None
    assert v_up_calls[-1]["out_fp8"] is not None
    assert isinstance(attn.o_proj.seen[-1], QuantizedActivation)
