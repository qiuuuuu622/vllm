# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Kimi-K3 NVIDIA MLA hands its V head dim to the MLA DCP manager, so the
All-to-All combine can up-project by W_UV before the exchange (v_first) and
move V instead of L values per head."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

import vllm.models.kimi_k3.nvidia.mla as kimi_mla
import vllm.v1.attention.ops.dcp as dcp

KV_LORA_RANK, V_HEAD_DIM = 512, 128
WORLD_SIZE, LOCAL_HEADS = 8, 8


def test_kimi_mla_passes_v_head_dim_to_dcp_manager(monkeypatch):
    def _stub(*args, **kwargs):
        return nn.Linear(1, 1, bias=False)

    for name in (
        "ColumnParallelLinear",
        "MergedColumnParallelLinear",
        "ReplicatedLinear",
        "RowParallelLinear",
        "RMSNorm",
    ):
        monkeypatch.setattr(kimi_mla, name, _stub)
    monkeypatch.setattr(kimi_mla, "get_tensor_model_parallel_world_size", lambda: 1)
    impl = SimpleNamespace(dcp_world_size=-1, lse_base_on_e=True, q_pad_num_heads=None)
    backend = SimpleNamespace(get_impl_cls=lambda: lambda **kwargs: impl)
    monkeypatch.setattr(kimi_mla, "get_attn_backend", lambda *a, **kw: backend)
    monkeypatch.setattr(kimi_mla, "_init_kv_cache_quant", lambda *a: None)
    monkeypatch.setattr(kimi_mla, "get_mla_prefill_backend", lambda cfg: MagicMock())
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=WORLD_SIZE
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(kimi_mla, "get_current_vllm_config", lambda: vllm_config)
    dcp_group = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(kimi_mla, "get_dcp_group", lambda: dcp_group)
    manager_cls = MagicMock()
    monkeypatch.setattr(kimi_mla, "MLADCPManager", manager_cls)

    # Built on meta, as under the weight-cache loader.
    with torch.device("meta"):
        layer = kimi_mla.MultiHeadLatentAttention(
            SimpleNamespace(rms_norm_eps=1e-6),
            hidden_size=64,
            num_heads=LOCAL_HEADS,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=V_HEAD_DIM,
            q_lora_rank=32,
            kv_lora_rank=KV_LORA_RANK,
            prefix="model.layers.0.self_attn",
        )

    assert layer.dcp_manager is manager_cls.return_value
    kwargs = manager_cls.call_args.kwargs
    assert kwargs["output_head_dim"] == KV_LORA_RANK
    assert kwargs["v_head_dim"] == V_HEAD_DIM
    # The collective workspaces go on the DCP group's device.
    assert kwargs["device"] == dcp_group.device


def _manager(monkeypatch, v_head_dim):
    """A non-direct A2A manager: the NCCL A2A combine with v_up_proj."""
    group = MagicMock(world_size=WORLD_SIZE, rank_in_group=0)
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    for name in (
        "get_direct_dcp_a2a_workspace",
        "get_direct_dcp_q_gather_workspace",
        "get_b12x_pcie_dcp_a2a",
    ):
        monkeypatch.setattr(dcp, name, MagicMock(return_value=None))
    config = MagicMock()
    config.parallel_config.num_ubatches = 1
    config.parallel_config.dcp_comm_backend = "a2a"
    config.scheduler_config.max_num_batched_tokens = 256
    config.scheduler_config.max_num_seqs = 64
    config.num_speculative_tokens = 0
    config.speculative_config = None
    config.compilation_config.max_cudagraph_capture_size = 0
    config.kernel_config.enable_jit_warmup = False
    return dcp.MLADCPManager(
        vllm_config=config,
        device=torch.device("cpu"),
        num_heads=LOCAL_HEADS,
        query_head_dim=KV_LORA_RANK + 64,
        output_head_dim=KV_LORA_RANK,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        v_head_dim=v_head_dim,
    )


@pytest.mark.parametrize(
    ("v_head_dim", "expected"),
    [
        # Roofline: v_first from B * (L - V) * 32 >= L * V, i.e. B >= 6.
        (V_HEAD_DIM, ["latent_first", "latent_first", "v_first", "v_first"]),
        # Without V the policy can never move V values: always latent_first.
        (None, ["latent_first"] * 4),
    ],
)
def test_a2a_v_up_proj_strategy_reads_v_head_dim(monkeypatch, v_head_dim, expected):
    manager = _manager(monkeypatch, v_head_dim)
    assert manager.v_up_proj_combine is not None
    assert manager.policy.v_head_dim == v_head_dim
    assert [manager.policy.select_a2a_v_up_proj(b) for b in (1, 5, 6, 64)] == expected


@pytest.mark.parametrize(
    ("num_tokens", "wire_dim"), [(2, KV_LORA_RANK), (64, V_HEAD_DIM)]
)
def test_a2a_v_up_proj_combine_moves_v_values(monkeypatch, num_tokens, wire_dim):
    """v_first exchanges V-wide head rows; both orders give the same output."""
    manager = _manager(monkeypatch, V_HEAD_DIM)
    wire_dims: list[int] = []

    def _rank0_reduce(x, lse, cp_group, *, out=None, **kwargs):
        # Stand-in for the A2A LSE merge: rank 0 keeps its own heads.
        wire_dims.append(x.shape[-1])
        local = x[:, :LOCAL_HEADS]
        return local.clone() if out is None else out.copy_(local)

    monkeypatch.setattr(dcp, "dcp_a2a_lse_reduce", _rank0_reduce)
    total_heads = LOCAL_HEADS * WORLD_SIZE
    torch.manual_seed(0)
    partial = torch.randn(num_tokens, total_heads, KV_LORA_RANK)
    w_uv = torch.randn(total_heads, KV_LORA_RANK, V_HEAD_DIM)
    out = torch.empty(num_tokens, LOCAL_HEADS * V_HEAD_DIM)
    manager.v_up_proj_combine(partial, torch.zeros(num_tokens, total_heads), w_uv, out)

    assert wire_dims == [wire_dim]
    expected = torch.bmm(partial[:, :LOCAL_HEADS].transpose(0, 1), w_uv[:LOCAL_HEADS])
    # Same math; the up-projection over all heads may sum in another order.
    torch.testing.assert_close(
        out.view(num_tokens, LOCAL_HEADS, V_HEAD_DIM),
        expected.transpose(0, 1),
        atol=2e-4,
        rtol=1e-4,
    )
