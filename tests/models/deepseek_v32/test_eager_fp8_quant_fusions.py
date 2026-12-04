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
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutedScaleMode,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.model_executor.layers.fusion.quant_activation import (
    FP8_E4M3_MIN_SCALE,
    QuantizedActivation,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)


@pytest.fixture(autouse=True)
def _vllm_config_context():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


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


def test_deepseek_v2_mlp_explicit_quant_activation_and_act_quant(monkeypatch):
    """DeepseekV2MLP takes QuantizedActivation directly and delegates act+quant."""
    assert not hasattr(ds2_mod.DeepseekV2MLP, "set_prequant")
    assert not hasattr(ds2_mod.DeepseekV2MLP, "clear_prequant")

    mlp = object.__new__(ds2_mod.DeepseekV2MLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj = _DummyLinear(16, fp8=True)
    mlp.down_proj = _DummyLinear(8, fp8=True)
    mlp.act_fn = SiluAndMul()

    act_calls: list[tuple[torch.nn.Module, torch.Tensor, torch.nn.Module]] = []

    def _fake_maybe(act_fn, x, linear):
        act_calls.append((act_fn, x, linear))
        return _make_qa(torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype))

    monkeypatch.setattr(ds2_mod, "maybe_fused_act_quant", _fake_maybe)

    x = torch.randn(4, 8, dtype=torch.bfloat16)
    qa = _make_qa(x)

    out_qa = mlp(qa)
    assert out_qa.shape == (4, 8)
    assert mlp.gate_up_proj.seen[-1] is qa
    assert isinstance(mlp.down_proj.seen[-1], QuantizedActivation)
    assert len(act_calls) == 1

    out_plain = mlp(x)
    assert out_plain.shape == (4, 8)
    assert mlp.gate_up_proj.seen[-1] is x
    assert len(act_calls) == 2


@pytest.mark.parametrize("mk_overlap", [False, True])
def test_moe_runner_explicit_shared_experts_quant_activation(mk_overlap):
    """QuantizedActivation flows explicitly through DeepseekV2MoE -> MoERunner
    -> SharedExperts (NO_OVERLAP and MK_INTERNAL_OVERLAPPED) -> DeepseekV2MLP."""
    shared_mlp = object.__new__(ds2_mod.DeepseekV2MLP)
    torch.nn.Module.__init__(shared_mlp)
    shared_mlp.gate_up_proj = _DummyLinear(32, fp8=True)
    shared_mlp.down_proj = _DummyLinear(16, fp8=True)
    shared_mlp.act_fn = SiluAndMul()

    parallel_cfg = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=16,
        intermediate_size=16,
        intermediate_size_per_partition=16,
        num_local_experts=4,
        num_logical_experts=4,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=parallel_cfg,
        in_dtype=torch.bfloat16,
        max_num_tokens=16,
        is_lora_enabled=False,
    )
    shared = SharedExperts(
        shared_mlp,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: mk_overlap,
    )

    mk_impl = object.__new__(FusedMoEKernelModularImpl)
    mk_impl.prepare_finalize = SimpleNamespace(
        supports_async=lambda: mk_overlap,
        supports_dbo=lambda: False,
        finalize=lambda *a, **kw: None,
        finalize_async=lambda *a, **kw: (None, lambda: None),
    )
    mk_impl.fused_experts = SimpleNamespace(
        finalize_weight_and_reduce_impl=lambda: None,
    )
    mk_impl.l2_prefetcher = None

    def _forward_modular(
        x,
        topk_weights,
        topk_ids,
        shared_experts=None,
        shared_experts_input=None,
        eplb_state=None,
    ):
        assert eplb_state is None
        out = torch.zeros_like(x)
        if mk_overlap:
            return mk_impl._finalize(
                out,
                out,
                x,
                topk_weights,
                topk_ids,
                False,
                shared_experts,
                shared_experts_input,
            )
        return out

    runner = object.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = moe_cfg
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.routed_scaling_factor = 1.0
    runner.routed_scale_mode = RoutedScaleMode.ROUTER
    runner.gate = None
    runner.shared_expert_gate = None
    runner.routing_front = None
    runner._shared_experts = shared
    runner.layer_name = "test.moe"
    runner._forward_entry = lambda *a, **kw: pytest.fail(
        "QuantizedActivation must bypass custom-op _forward_entry"
    )
    runner.router = SimpleNamespace(
        eplb_state=None,
        select_experts=lambda **kw: (
            torch.ones((kw["hidden_states"].shape[0], 2), dtype=torch.float32),
            torch.zeros((kw["hidden_states"].shape[0], 2), dtype=torch.int32),
        ),
    )
    runner.routed_experts = SimpleNamespace(
        _ensure_moe_quant_config_init=lambda: None,
        quant_method=SimpleNamespace(
            is_monolithic=False,
            supports_internal_mk=True,
            skip_forward_padding=True,
            has_unpadded_output=False,
            topk_indices_dtype=torch.int32,
            moe_kernel=None,
        ),
        forward_modular=_forward_modular,
    )

    moe = object.__new__(ds2_mod.DeepseekV2MoE)
    torch.nn.Module.__init__(moe)
    moe.is_sequence_parallel = False
    moe.shared_experts = shared_mlp
    moe.experts = runner

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    qa = _make_qa(x)
    with set_forward_context(None, get_current_vllm_config()):
        out = moe(x, shared_experts_input=qa)
    assert out.shape == (4, 16)
    assert shared_mlp.gate_up_proj.seen[-1] is qa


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

    moe = object.__new__(ds2_mod.DeepseekV2MoE)
    torch.nn.Module.__init__(moe)
    moe.shared_experts = shared
    moe_seen: list[object] = []

    def _moe_forward(x, already_sequence_parallel=False, shared_experts_input=None):
        moe_seen.append((x, already_sequence_parallel, shared_experts_input))
        return shared(shared_experts_input if shared_experts_input is not None else x)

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
    assert isinstance(moe_seen[-1][2], QuantizedActivation)  # type: ignore[index]
    assert shared.gate_up_proj.seen[-1] is moe_seen[-1][2]  # type: ignore[index]

    # Dense layer passes post_qa directly to DeepseekV2MLP without writing BF16 y.
    dense_mlp = object.__new__(ds2_mod.DeepseekV2MLP)
    torch.nn.Module.__init__(dense_mlp)
    dense_mlp.gate_up_proj = _DummyLinear(32, fp8=True)
    dense_mlp.down_proj = _DummyLinear(16, fp8=True)
    dense_mlp.act_fn = SiluAndMul()
    layer.mlp = dense_mlp
    norm_calls.clear()
    out_dense, _ = layer(positions, x, residual)
    assert out_dense.shape == (4, 16)
    assert norm_calls[-1] == (True, False)
    assert isinstance(dense_mlp.gate_up_proj.seen[-1], QuantizedActivation)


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
    attn.pcp_shard_decode_requests = False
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
    attn.W_UK_T_mxfp8 = None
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
    # MXFP8 W_UV_dcp_mxfp8 must also enable Site (c) when W_UV_dcp is None.
    orig_w_uv_dcp = attn.W_UV_dcp
    attn.W_UV_dcp = None
    attn.W_UV_dcp_mxfp8 = None
    assert not attn._use_fused_dcp_o_proj_fp8(4, torch.bfloat16)
    attn.W_UV_dcp_mxfp8 = object()  # type: ignore[assignment]
    assert attn._use_fused_dcp_o_proj_fp8(4, torch.bfloat16)
    attn.W_UV_dcp_mxfp8 = None
    attn.W_UV_dcp = orig_w_uv_dcp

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


@pytest.mark.parametrize("has_indexer", [False, True])
def test_attention_sp_pack_widths_and_dispatch(monkeypatch, has_indexer: bool):
    """DeepseekV32Attention advertises packed uint8 widths and routes SP pack."""
    from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
        all_gather_widths,
    )

    attn = object.__new__(v32_attn_mod.DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.layer_name = "layer3"
    attn._tp_size = 8
    attn._is_mtp_layer = False
    attn.sequence_parallel_moe = True
    monkeypatch.setattr(attn, "supports_dense_mha_prefill", False)
    attn.q_lora_rank = 2048
    attn.kv_lora_rank = 512
    attn.qk_nope_head_dim = 192
    attn.qk_rope_head_dim = 64
    attn.qk_head_dim = 256
    attn.v_head_dim = 256
    attn.num_local_heads = 8
    attn.dcp_q_replicate = True
    attn.skip_topk = False
    attn.use_pcp = False
    attn.hisparse_cache = None
    attn._fuse_mla_cache_write = False
    attn.kv_cache_dtype = "nvfp4_ds_mla"
    attn.attn_backend = SimpleNamespace(get_name=lambda: "FLASHINFER_MLA_SPARSE_SM120")
    attn.q_a_layernorm = RMSNorm(2048)
    attn.kv_a_layernorm = RMSNorm(512)
    attn.q_b_proj = _DummyLinear(2048, fp8=True)
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((16, 64)))
    attn.indexer = (
        SimpleNamespace(head_dim=128, n_head=32, wq_b=_DummyLinear(4096, fp8=True))
        if has_indexer
        else None
    )

    monkeypatch.setattr(v32_attn_mod, "HAS_TRITON", True)
    monkeypatch.setattr(v32_attn_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        v32_attn_mod.current_platform, "has_device_capability", lambda cap: True
    )
    monkeypatch.setattr(
        v32_attn_mod, "can_pdl_fp8_token_quant", lambda consumer, dim: True
    )
    monkeypatch.setattr(v32_attn_mod.envs, "VLLM_BATCH_INVARIANT", False)

    expected_bytes = 2800 if has_indexer else 2480
    assert attn.tp_all_gather_widths == ((expected_bytes, torch.uint8),)
    assert all_gather_widths([attn], torch.bfloat16) == {expected_bytes // 2}

    # MTP layer advertises both non-indexer and indexer packed widths.
    if has_indexer:
        attn._is_mtp_layer = True
        assert attn.tp_all_gather_widths == (
            (2480, torch.uint8),
            (2800, torch.uint8),
        )
        assert all_gather_widths([attn], torch.bfloat16) == {1240, 1400}
