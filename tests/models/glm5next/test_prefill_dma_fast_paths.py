# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for GLM-5.3 MTP prefill fast paths and SP embedding reduce-scatter."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

import vllm.model_executor.layers.attention.kv_transfer_utils as kv_transfer_utils
import vllm.model_executor.layers.attention.mla_attention as mla_attention
import vllm.model_executor.layers.vocab_parallel_embedding as vpe_mod
import vllm.models.common.ops.sequence_parallel as sp_ops
from vllm.config.compilation import CUDAGraphMode
from vllm.models.glm5next.common import mtp as glm_mtp
from vllm.models.glm5next.common.attention import Glm5NextMLAAttention
from vllm.models.glm5next.common.model import Glm5NextDecoderLayer
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator


@pytest.mark.parametrize("num_tokens", [16, 13])
def test_sp_embedding_reduce_scatter_matches_all_reduce_then_shard(
    monkeypatch, num_tokens: int
):
    tp_size = 4
    vocab_size = 64
    hidden_size = 8
    torch.manual_seed(0)
    full_weight = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
    input_ids = torch.randint(0, vocab_size, (num_tokens,), dtype=torch.long)

    # Simulate per-rank VocabParallelEmbedding partial outputs (no all-reduce).
    shard_size = vocab_size // tp_size
    partials = []
    for rank in range(tp_size):
        start, end = rank * shard_size, (rank + 1) * shard_size
        mask = (input_ids < start) | (input_ids >= end)
        local_ids = (input_ids - start).clamp(0, shard_size - 1)
        out = torch.nn.functional.embedding(local_ids, full_weight[start:end])
        out = out.masked_fill(mask.unsqueeze(-1), 0)
        partials.append(out)

    # Reference: all-reduce across TP, then sp_shard per rank.
    full_reduced = sum(partials)
    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: tp_size)
    ref_shards = []
    for rank in range(tp_size):
        monkeypatch.setattr(
            sp_ops, "get_tensor_model_parallel_rank", lambda _r=rank: _r
        )
        ref_shards.append(sp_ops.sp_shard(full_reduced))

    # Optimized: pad + reduce_scatter directly across TP.
    sp_pad = (-num_tokens) % tp_size
    padded_partials = [
        torch.nn.functional.pad(p, (0, 0, 0, sp_pad)) if sp_pad else p for p in partials
    ]
    reduced_padded = sum(padded_partials)
    chunk = reduced_padded.shape[0] // tp_size
    for rank in range(tp_size):
        rs_shard = reduced_padded[rank * chunk : (rank + 1) * chunk]
        assert torch.equal(rs_shard, ref_shards[rank])

    # Verify VocabParallelEmbedding.forward respects reduce_results=False override.
    ar_called = False

    def _forbid_ar(_t):
        nonlocal ar_called
        ar_called = True
        return _t

    monkeypatch.setattr(vpe_mod, "tensor_model_parallel_all_reduce", _forbid_ar)
    emb = object.__new__(vpe_mod.VocabParallelEmbedding)
    nn.Module.__init__(emb)
    emb.tp_size = tp_size
    emb.tp_rank = 1
    emb.use_fused_embedding = False
    emb.reduce_results = True
    emb.parallel_group = None
    emb.embedding_dim = hidden_size
    emb.shard_indices = vpe_mod.VocabParallelEmbeddingShardIndices(
        shard_size, 2 * shard_size, 0, 0, shard_size, 2 * shard_size, 0, 0
    )
    emb.weight = nn.Parameter(full_weight[shard_size : 2 * shard_size].clone())
    emb.quant_method = SimpleNamespace(
        embedding=lambda layer, ids: torch.nn.functional.embedding(ids, layer.weight)
    )

    partial = emb(input_ids, reduce_results=False)
    assert not ar_called
    assert torch.equal(partial, partials[1])


def test_mla_update_kv_cache_only_invokes_kv_connector_hooks(monkeypatch):
    events: list[str] = []

    class _FakeConnector:
        def has_connector_metadata(self):
            return True

        def wait_for_layer_load(self, layer_name):
            events.append(f"wait:{layer_name}")

        def save_kv_layer(self, layer_name, kv_cache, attn_metadata):
            events.append(f"save:{layer_name}")

    class _FakeLayer:
        layer_name = "mtp.attn"
        kv_sharing_target_layer_name = None
        kv_cache_dtype = "auto"
        _k_scale = torch.tensor(1.0)
        kv_cache = torch.zeros(4, 8)
        hisparse_cache = SimpleNamespace(
            finish_kv_update=lambda: events.append("finish_hisparse")
        )

        def prepare_kv_cache_update(self, attn_metadata):
            events.append("prepare")

        def update_kv_cache(self, kv_c, k_pe, kv_cache, slot_mapping, *args):
            events.append(f"update:{kv_c.shape[0]}")

    fake_layer = _FakeLayer()
    fake_meta = SimpleNamespace(tag="meta")
    fake_slots = torch.arange(3)

    monkeypatch.setattr(kv_transfer_utils, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(kv_transfer_utils, "is_v1_kv_transfer_group", lambda: True)
    monkeypatch.setattr(
        kv_transfer_utils, "get_kv_transfer_group", lambda: _FakeConnector()
    )

    from vllm.forward_context import ForwardContext, override_forward_context

    fc = ForwardContext(
        no_compile_layers={"mtp.attn": fake_layer},
        attn_metadata=cast(Any, {"mtp.attn": fake_meta}),
        slot_mapping={"mtp.attn": fake_slots},
    )
    with override_forward_context(fc):
        mla_attention.MLAAttention.update_kv_cache_only(
            fake_layer, torch.randn(3, 4), torch.randn(3, 1, 2)
        )
    assert events == [
        "wait:mtp.attn",
        "prepare",
        "update:3",
        "finish_hisparse",
        "save:mtp.attn",
    ]


def test_mtp_layer_kv_cache_only_and_sample_rows_fast_paths(monkeypatch):
    """Verify kv_cache_only skips attention/MoE and sample_rows matches full."""
    hidden = 8
    num_tokens = 12
    sample_rows = torch.tensor([3, 7, 11], dtype=torch.int64)
    torch.manual_seed(7)

    # Stub fused_eh_norm with pure-PyTorch equivalent for CPU execution.
    def _cpu_eh_norm(positions, embeds, prev, ew, hw, eps):
        e = embeds.clone()
        e[positions == 0] = 0
        e = e * torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + eps) * ew
        h = prev * torch.rsqrt(prev.pow(2).mean(-1, keepdim=True) + eps) * hw
        return torch.cat([e, h], dim=-1)

    monkeypatch.setattr(glm_mtp, "fused_eh_norm", _cpu_eh_norm)

    class _SimpleRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.variance_epsilon = eps

        def forward(self, x, residual=None):
            if residual is not None:
                x = x + residual
                res = x
                y = x * torch.rsqrt(
                    x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
                )
                return y * self.weight, res
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            return y * self.weight

    # Build a lightweight Glm5NextMLAAttention stub using real forward/kv_cache_only.
    attn_calls: list[str] = []
    kv_writes: list[tuple[torch.Tensor, torch.Tensor]] = []
    indexer_writes: list[torch.Tensor] = []

    o_proj_w = torch.randn(hidden, hidden)
    qkv_w = torch.randn(hidden + 6, hidden)  # q_lora=hidden, kv_lora=4, rope=2

    attn = object.__new__(Glm5NextMLAAttention)
    nn.Module.__init__(attn)
    attn.sequence_parallel_input = False
    attn.q_lora_rank = hidden
    attn.kv_lora_rank = 4
    attn.qk_rope_head_dim = 2
    attn.rotary_emb = None
    attn.is_v32 = True
    attn.indexer_rope_emb = None
    attn.fused_qkv_a_proj = lambda x: (x @ qkv_w.T, None)
    attn.kv_a_layernorm = _SimpleRMSNorm(4)

    def _o_proj(x):
        attn_calls.append(f"o_proj:{x.shape[0]}")
        return x @ o_proj_w.T, None

    attn.o_proj = _o_proj
    attn.indexer = SimpleNamespace(
        write_k_cache_only=lambda h, pos, rope: indexer_writes.append(h.clone())
    )

    def _fake_mla_wrapper(positions, x, skip_o_proj=False):
        attn_calls.append(f"mla:{x.shape[0]}")
        out = x * 0.5 + 0.1
        return out if skip_o_proj else attn.o_proj(out)[0]

    attn.mla_attn = _fake_mla_wrapper
    attn.mla_attn.mla_attn = SimpleNamespace(
        update_kv_cache_only=lambda kv_c, k_pe: kv_writes.append(
            (kv_c.clone(), k_pe.clone())
        )
    )

    mlp_w = torch.randn(hidden, hidden)
    mlp_calls: list[int] = []

    def _fake_mlp(x):
        mlp_calls.append(x.shape[0])
        return torch.nn.functional.silu(x) @ mlp_w.T

    block = object.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(block)
    block.mhc = False
    block.is_mtp_layer = True
    block.input_layernorm = _SimpleRMSNorm(hidden)
    block.post_attention_layernorm = _SimpleRMSNorm(hidden)
    block.self_attn = attn
    block.mlp = _fake_mlp

    layer = object.__new__(glm_mtp.Glm5NextMultiTokenPredictorLayer)
    nn.Module.__init__(layer)
    layer.enorm = _SimpleRMSNorm(hidden)
    layer.hnorm = _SimpleRMSNorm(hidden)
    layer.eh_proj = nn.Linear(hidden * 2, hidden, bias=False)
    layer.mtp_block = block
    layer.shared_head = SimpleNamespace(norm=_SimpleRMSNorm(hidden))

    input_ids = torch.arange(num_tokens)
    positions = torch.arange(num_tokens)
    prev_h = torch.randn(num_tokens, hidden)
    embeds = torch.randn(num_tokens, hidden)

    # 1. Full baseline forward.
    full_out, _ = layer(input_ids, positions, prev_h, inputs_embeds=embeds)
    assert mlp_calls == [num_tokens]
    assert attn_calls == [f"mla:{num_tokens}", f"o_proj:{num_tokens}"]

    # 2. sample_rows forward: o_proj and mlp run ONLY on len(sample_rows) rows,
    #    output at sample_rows matches full forward identically.
    attn_calls.clear()
    mlp_calls.clear()
    sliced_out, _ = layer(
        input_ids, positions, prev_h, inputs_embeds=embeds, sample_rows=sample_rows
    )
    assert mlp_calls == [len(sample_rows)]
    assert attn_calls == [f"mla:{num_tokens}", f"o_proj:{len(sample_rows)}"]
    torch.testing.assert_close(
        sliced_out[sample_rows], full_out[sample_rows], atol=1e-6, rtol=1e-6
    )

    # 3. kv_cache_only forward: skips attention/o_proj/mlp completely, writes
    #    MLA KV cache and indexer K cache from the exact input_layernorm output.
    attn_calls.clear()
    mlp_calls.clear()
    layer(input_ids, positions, prev_h, inputs_embeds=embeds, kv_cache_only=True)
    assert attn_calls == []
    assert mlp_calls == []
    assert len(kv_writes) == 1
    assert len(indexer_writes) == 1
    assert kv_writes[0][0].shape == (num_tokens, 4)
    assert kv_writes[0][1].shape == (num_tokens, 1, 2)
    assert indexer_writes[0].shape == (num_tokens, hidden)


def test_mtp_speculator_fast_path_gates_and_on_prefill_end():
    """Verify kv_cache_only / sample_rows gating and on_prefill_end guard."""
    compacted: list[int] = []
    spec = object.__new__(MTPSpeculator)
    spec.share_mtp_topk_indices = True
    spec.num_speculative_steps = 3
    spec.last_num_proposed_tokens = 0
    spec.last_token_indices = torch.arange(8)
    spec.model = SimpleNamespace(
        model=SimpleNamespace(
            compact_topk_indices=lambda rows: compacted.append(rows.numel())
        )
    )
    # num_speculative_tokens == 0 -> must NOT compact unused topk indices.
    spec.on_prefill_end(4)
    assert compacted == []

    spec.last_num_proposed_tokens = 3
    spec.on_prefill_end(4)
    assert compacted == [4]

    # Verify _run_model passes kv_cache_only or sample_rows only in eager mode.
    seen_kwargs: list[dict] = []

    class _FakeModel:
        def __call__(self, **kwargs):
            seen_kwargs.append(kwargs)
            return kwargs["hidden_states"]

    t_spec = object.__new__(MTPSpeculator)
    t_spec.pcp_manager = None
    t_spec.supports_mm_inputs = False
    t_spec.vllm_config = None
    t_spec.model = _FakeModel()
    t_spec.input_buffers = SimpleNamespace(
        input_ids=torch.arange(16),
        positions=torch.arange(16),
    )
    t_spec.hidden_states = torch.zeros(16, 4)

    import vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator as td_mod

    orig_ctx = td_mod.set_forward_context
    try:
        from contextlib import nullcontext

        td_mod.set_forward_context = lambda *a, **kw: nullcontext()
        t_spec._run_model(8, None, None, None, CUDAGraphMode.NONE, kv_cache_only=True)
        t_spec._run_model(
            8,
            None,
            None,
            None,
            CUDAGraphMode.NONE,
            sample_rows=torch.tensor([2, 7]),
        )
        t_spec._run_model(8, None, None, None, CUDAGraphMode.NONE)
    finally:
        td_mod.set_forward_context = orig_ctx

    assert seen_kwargs[0].get("kv_cache_only") is True
    assert "sample_rows" not in seen_kwargs[0]
    assert "kv_cache_only" not in seen_kwargs[1]
    assert torch.equal(seen_kwargs[1]["sample_rows"], torch.tensor([2, 7]))
    assert "kv_cache_only" not in seen_kwargs[2]
    assert "sample_rows" not in seen_kwargs[2]
