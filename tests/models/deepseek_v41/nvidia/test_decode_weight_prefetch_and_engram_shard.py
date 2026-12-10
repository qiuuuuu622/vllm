# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 hidden-dim TP sharded Engram.wkv gate."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vllm.envs as envs
import vllm.triton_utils as triton_utils
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
    all_gather_widths,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.modelopt import KMxfp8Static
from vllm.models.deepseek_v41.amd import sharded_engram as rocm_engram_ops
from vllm.models.deepseek_v41.amd.sharded_engram import RocmEngram
from vllm.models.deepseek_v41.common import engram as engram_ops
from vllm.models.deepseek_v41.common.engram import ROW_PARALLEL_WKV_MAX_ROWS, Engram
from vllm.models.deepseek_v41.nvidia.specialized_decode.engram.prefetch import (
    prefetchable,
)
from vllm.platforms import current_platform


def _make_vllm_config(monkeypatch: pytest.MonkeyPatch) -> VllmConfig:
    if current_platform.is_cpu() and not triton_utils.HAS_TRITON:
        monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    return VllmConfig()


def _build_cpu_engram(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tp_size: int,
    tp_rank: int,
    dim: int = 5120,
    hc_mult: int = 4,
    use_sequence_parallel: bool = False,
    shard_wkv_gate: bool = True,
    row_parallel_wkv: bool = True,
    quant_config=None,
) -> Engram:
    config = SimpleNamespace(hidden_size=dim, hc_mult=hc_mult, rms_norm_eps=1e-6)
    layout = SimpleNamespace(max_ngram_size=3, n_heads=12, head_dim=256)
    n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
    tp = SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank)
    monkeypatch.setattr(parallel_state, "_TP", tp)
    monkeypatch.setattr(
        Engram,
        "_create_embedding",
        lambda self, _layout, _idx: SimpleNamespace(
            tp_size=tp_size,
            dp_size=1,
            n_hash_cols=n_hash_cols,
            part_n_hash_cols=n_hash_cols // tp_size,
            dim=layout.head_dim,
            cpu_offload=False,
        ),
    )
    monkeypatch.setattr(Engram, "_init_staging", lambda *args: None)
    with set_current_vllm_config(_make_vllm_config(monkeypatch)):
        return Engram(
            config,
            quant_config,
            layout,
            0,
            use_sequence_parallel=use_sequence_parallel,
            prefix="model.layers.1.engram",
            row_parallel_wkv=row_parallel_wkv,
            shard_wkv_gate=shard_wkv_gate,
        )


def test_sharded_engram_eligibility_and_all_gather_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engram = _build_cpu_engram(monkeypatch, tp_size=8, tp_rank=0, dim=5120, hc_mult=4)
    assert engram.kv_shards == 8
    assert isinstance(engram.wkv, MergedColumnParallelLinear)
    assert engram.wkv.output_size_per_partition == 5 * 640
    assert engram.tp_all_gather_width == 640 + 16
    assert 656 in all_gather_widths([engram], dtype=torch.bfloat16)

    # Guards: column gather and EngramPrefetch reject sharded-gate Engram.
    with pytest.raises(AssertionError):
        engram.set_column_gather(lambda x: x)
    engram._prefetch_stream = object()  # type: ignore[assignment]
    engram._prefetch_done = {}
    assert not prefetchable(engram)

    # Sequence-parallel, TP1, and misaligned block sizes fall back to replicated.
    sp_engram = _build_cpu_engram(
        monkeypatch, tp_size=8, tp_rank=0, dim=5120, use_sequence_parallel=True
    )
    assert sp_engram.kv_shards == 1
    assert sp_engram.tp_all_gather_width is None
    assert type(sp_engram.wkv) is ColumnParallelLinear

    tp1_engram = _build_cpu_engram(monkeypatch, tp_size=1, tp_rank=0, dim=5120)
    assert tp1_engram.kv_shards == 1
    assert tp1_engram.tp_all_gather_width is None

    unaligned_quant = SimpleNamespace(
        weight_block_size=[128, 128],
        online_quantization_config=None,
        get_quant_method=lambda *a, **kw: UnquantizedLinearMethod(),
    )
    unaligned = _build_cpu_engram(
        monkeypatch, tp_size=4, tp_rank=0, dim=256, quant_config=unaligned_quant
    )
    assert unaligned.kv_shards == 1

    # RocmEngram delegates cleanly to Engram(shard_wkv_gate=_shards_engram_gate()).
    monkeypatch.setattr(rocm_engram_ops, "_shards_engram_gate", lambda: True)
    config = SimpleNamespace(hidden_size=256, hc_mult=4, rms_norm_eps=1e-6)
    layout = SimpleNamespace(max_ngram_size=3, n_heads=2, head_dim=64)
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=4, rank_in_group=1)
    )
    monkeypatch.setattr(RocmEngram, "_create_embedding", lambda *args: None)
    monkeypatch.setattr(RocmEngram, "_init_staging", lambda *args: None)
    with set_current_vllm_config(_make_vllm_config(monkeypatch)):
        rocm = RocmEngram(config, None, layout, 0, False, "engram")
    assert rocm.kv_shards == 4
    assert rocm.tp_all_gather_width == 64 + 16


def test_sharded_engram_mxfp8_scale_and_weight_loading_matches_tp1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MergedColumnParallelLinear + KMxfp8Static scale loader reproduces exact
    per-rank key/value slices from one fused checkpoint tensor."""
    tp_size, hc_mult, dim, in_dim = 4, 4, 256, 128
    width = dim // tp_size
    torch.manual_seed(0)
    full_weight = torch.randn((hc_mult + 1) * dim, in_dim, dtype=torch.bfloat16)
    # Block-32 row-grouped checkpoint scale [N / 32, K / 32], matching DSv4.1.
    full_scale_blk = torch.randint(
        118, 128, ((hc_mult + 1) * dim // 32, in_dim // 32), dtype=torch.uint8
    )
    expected_scales_expanded = full_scale_blk.repeat_interleave(32, dim=0)

    x = torch.randn(5, in_dim, dtype=torch.bfloat16)
    ref_out = (x @ full_weight.T).view(5, hc_mult + 1, tp_size, width)

    ctx = SimpleNamespace(scale_block_size=(32, 32))
    for rank in range(tp_size):
        monkeypatch.setattr(
            parallel_state,
            "_TP",
            SimpleNamespace(world_size=tp_size, rank_in_group=rank),
        )
        with set_current_vllm_config(_make_vllm_config(monkeypatch)):
            wkv = MergedColumnParallelLinear(
                in_dim,
                [dim] * (hc_mult + 1),
                bias=False,
                gather_output=False,
                return_bias=False,
                params_dtype=torch.bfloat16,
            )
        weight = wkv.get_parameter("weight")
        wkv.weight_loader(weight, full_weight)
        local_out = x @ weight.T
        torch.testing.assert_close(
            local_out,
            ref_out[:, :, rank].reshape(5, (hc_mult + 1) * width),
            rtol=1e-2,
            atol=1e-2,
        )

        # Verify KMxfp8Static block-32 scale loader into MergedColumnParallelLinear.
        scale_param = nn.Parameter(
            torch.empty((hc_mult + 1) * width, in_dim // 32, dtype=torch.uint8),
            requires_grad=False,
        )
        scale_param.output_dim = 0  # type: ignore[attr-defined]
        scale_loader = KMxfp8Static.get_scale_weight_loader(wkv.weight_loader, ctx)
        scale_loader(scale_param, full_scale_blk)
        expected_rank_scale = expected_scales_expanded.view(
            hc_mult + 1, tp_size, width, in_dim // 32
        )[:, rank].reshape((hc_mult + 1) * width, in_dim // 32)
        assert torch.equal(scale_param.data, expected_rank_scale)


def test_sharded_engram_forward_dispatches_wkv_row_vs_sharded_wkv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`M <= ROW_PARALLEL_WKV_MAX_ROWS` uses unsharded `wkv_row` + `_post_wkv`,
    while larger steps use sharded `wkv` + `_post_wkv_sharded`."""
    engram = _build_cpu_engram(
        monkeypatch, tp_size=4, tp_rank=0, dim=256, hc_mult=4, row_parallel_wkv=True
    )
    assert engram.wkv_row is not None and engram.kv_shards == 4
    n_hash = engram.embed_tokens.n_hash_cols
    head_dim = engram.embed_tokens.dim

    calls: list[tuple[str, bool | None]] = []
    monkeypatch.setattr(
        engram,
        "_ready_rows",
        lambda t: torch.zeros(t, n_hash // 4, head_dim, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        engram,
        "embed",
        lambda ids: torch.zeros(ids.shape[0], n_hash, head_dim, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        engram.wkv_row,
        "forward",
        lambda x: torch.zeros(x.shape[0], 5 * 256, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        engram.wkv,
        "forward",
        lambda x: torch.zeros(x.shape[0], 5 * 64, dtype=torch.bfloat16),
    )

    def _fake_post_wkv(h, kv, _mask, _n, *, sharded=None):
        calls.append((f"shape={tuple(kv.shape)}", sharded))
        return h

    monkeypatch.setattr(engram, "_post_wkv", _fake_post_wkv)

    for num_tokens, expected_cols, expected_sharded in (
        (ROW_PARALLEL_WKV_MAX_ROWS, 5 * 256, False),
        (ROW_PARALLEL_WKV_MAX_ROWS + 1, 5 * 64, True),
    ):
        h = torch.zeros(num_tokens, 4, 256, dtype=torch.bfloat16)
        ids = torch.zeros(num_tokens, n_hash, dtype=torch.int32)
        engram(h, ids)
        assert calls[-1] == (f"shape=({num_tokens}, {expected_cols})", expected_sharded)


def test_sharded_gate_packed_algebraic_equivalence() -> None:
    """CPU verification of packed [value_slice | fp32 (key_sq, dot)] reduction."""
    torch.manual_seed(0)
    num_tokens, hc_mult, dim, tp_size = 7, 4, 256, 8
    width = dim // tp_size
    eps, clamp_value = 1e-6, 1e-6

    hidden = torch.randn(num_tokens, hc_mult, dim, dtype=torch.bfloat16)
    kv = torch.randn(num_tokens, (hc_mult + 1) * dim, dtype=torch.bfloat16)
    q_w = torch.randn(hc_mult, dim, dtype=torch.bfloat16)
    k_w = torch.randn(hc_mult, dim, dtype=torch.bfloat16)
    mask = torch.arange(num_tokens) % 2 == 0

    # Full reference.
    h_f = hidden.float()
    key_f = kv[:, : hc_mult * dim].float().view(num_tokens, hc_mult, dim)
    val_f = kv[:, hc_mult * dim :].float()
    qw_kw = q_w.float() * k_w.float()
    dot_ref = (
        (h_f * qw_kw * key_f).sum(-1)
        * torch.rsqrt(h_f.square().mean(-1) + eps)
        * torch.rsqrt(key_f.square().mean(-1) + eps)
        * (dim**-0.5)
    )
    gate_ref = torch.sigmoid(
        torch.copysign(dot_ref.abs().clamp_min(clamp_value).sqrt(), dot_ref)
    ).masked_fill(~mask.unsqueeze(-1), 0.0)
    expected = (h_f + gate_ref.unsqueeze(-1) * val_f.unsqueeze(-2)).to(torch.bfloat16)

    # Sharded packed send -> dim-0 all_gather -> finish.
    parts = kv.view(num_tokens, hc_mult + 1, tp_size, width)
    sends = []
    for rank in range(tp_size):
        send = torch.empty(num_tokens, width + 4 * hc_mult, dtype=torch.bfloat16)
        send_f32 = send.view(torch.float32)
        send[:, :width] = parts[:, hc_mult, rank]
        s = rank * width
        h_s = hidden[:, :, s : s + width].float()
        k_s = parts[:, :hc_mult, rank].float()
        w_s = (q_w[:, s : s + width].float() * k_w[:, s : s + width].float()).unsqueeze(
            0
        )
        for hc in range(hc_mult):
            send_f32[:, width // 2 + 2 * hc] = (k_s[:, hc] ** 2).sum(-1)
            send_f32[:, width // 2 + 2 * hc + 1] = (
                h_s[:, hc] * w_s[:, hc] * k_s[:, hc]
            ).sum(-1)
        sends.append(send)

    gathered = torch.cat(sends, dim=0)
    gathered_f32 = gathered.view(torch.float32).view(tp_size, num_tokens, -1)
    key_sq = torch.stack(
        [gathered_f32[:, :, width // 2 + 2 * hc].sum(0) for hc in range(hc_mult)],
        dim=-1,
    )
    dot = torch.stack(
        [gathered_f32[:, :, width // 2 + 2 * hc + 1].sum(0) for hc in range(hc_mult)],
        dim=-1,
    )
    dot = (
        dot
        * torch.rsqrt(h_f.square().mean(-1) + eps)
        * torch.rsqrt(key_sq / dim + eps)
        * (dim**-0.5)
    )
    gate = torch.sigmoid(
        torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot)
    ).masked_fill(~mask.unsqueeze(-1), 0.0)
    value = gathered[:, :width].view(tp_size, num_tokens, width).permute(1, 0, 2)
    value = value.reshape(num_tokens, dim).float()
    actual = (h_f + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(torch.bfloat16)

    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def test_env_knobs_in_compile_factors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_SHARD_WKV", "0")
    factors = envs.compile_factors()
    assert factors["VLLM_DSV41_ENGRAM_SHARD_WKV"] is False
    # Touch engram_ops import so module-level Triton kernels stay importable.
    assert engram_ops._engram_gate_partials_kernel is not None
    assert engram_ops._engram_gate_finish_kernel is not None


@pytest.mark.parametrize(
    ("tp_size", "dp_size", "expected_width"),
    [
        (8, 1, 3 * 256),
        (4, 2, 2 * 3 * 256),
        (1, 1, None),
    ],
)
def test_parallel_engram_embedding_registers_tp_all_gather_width(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    dp_size: int,
    expected_width: int | None,
) -> None:
    """`ParallelEngramEmbedding.tp_all_gather_width` matches the exact BF16 row
    width passed to `tensor_model_parallel_all_gather(..., dim=1)` across both
    TP-only and DP+TP sharding."""
    monkeypatch.setattr(engram_ops, "get_engram_dp_size", lambda: dp_size)
    monkeypatch.setattr(
        engram_ops, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(engram_ops, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(engram_ops, "engram_head_shard_rank", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(multi_processor_count=16),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    if dp_size > 1:
        monkeypatch.setattr(
            engram_ops,
            "get_engram_dp_group",
            lambda: SimpleNamespace(cpu_group=object(), world_size=dp_size),
        )
        monkeypatch.setattr(
            engram_ops, "in_the_same_node_as", lambda *_a, **_kw: [True]
        )
        monkeypatch.setattr(
            current_platform,
            "visible_device_id_to_physical_device_id",
            lambda i: i,
        )
        monkeypatch.setattr(
            torch.distributed, "all_gather_object", lambda *a, **k: None
        )
        monkeypatch.setattr(current_platform, "is_fully_connected", lambda _ids: False)

    head_sizes = (16,) * 24
    with torch.device("meta"):
        emb = engram_ops.ParallelEngramEmbedding(
            num_embeddings=sum(head_sizes),
            dim=256,
            head_sizes=head_sizes,
        )
    assert emb.tp_all_gather_width == expected_width
    discovered = all_gather_widths([emb], dtype=torch.bfloat16)
    assert discovered == (set() if expected_width is None else {expected_width})


@pytest.mark.parametrize(
    ("tp_size", "expect_prefetch"),
    [
        (1, False),
        (4, True),
        (8, True),
    ],
)
def test_sm120_weight_prefetch_requires_tp_gt_1(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    expect_prefetch: bool,
) -> None:
    """SM120 L2 weight prefetch runs only when TP > 1 (boundary all-reduce)."""
    import vllm.models.deepseek_v41.nvidia.model as dsv41_model_mod
    from vllm.models.deepseek_v41.nvidia.ops.weight_prefetch import LayerWeightPrefetch

    class _FakeAttn(nn.Module):
        def __init__(self, *_a, **_kw) -> None:
            super().__init__()
            self.fused_wqa_wkv = nn.Identity()
            self.compressor = nn.Identity()
            self.indexer = nn.Identity()
            self.q_norm = nn.Identity()
            self.kv_norm = nn.Identity()
            self.wq_b = nn.Identity()
            self.wo_a = nn.Identity()
            self.wo_b = SimpleNamespace(tp_size=tp_size, reduce_results=True)

    class _FakeMoE(nn.Module):
        def __init__(self, *_a, **_kw) -> None:
            super().__init__()
            self.gate = nn.Identity()
            self.shared_experts = nn.Identity()

    monkeypatch.setattr(dsv41_model_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        dsv41_model_mod.current_platform,
        "is_device_capability_family",
        lambda fam: fam == 120,
    )
    monkeypatch.setattr(dsv41_model_mod, "_select_dsv4_attn_cls", lambda _c: _FakeAttn)
    monkeypatch.setattr(dsv41_model_mod, "DeepseekV4MoE", _FakeMoE)
    monkeypatch.setattr(dsv41_model_mod, "use_ampere_mhc", lambda: False)
    monkeypatch.setattr(dsv41_model_mod, "_use_sequence_parallel", lambda _c: False)
    monkeypatch.setattr(dsv41_model_mod, "_shard_fused_wqa_wkv", lambda _c: False)
    monkeypatch.setattr(dsv41_model_mod, "RMSNorm", lambda *_a, **_kw: nn.Identity())

    hf_config = SimpleNamespace(
        hidden_size=64,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_sinkhorn_iters=1,
        hc_eps=1e-6,
        sliding_window=128,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        quant_config=None,
        engram_config=None,
        speculative_config=None,
        uses_dsv41_encoder_only_handoff=False,
    )

    layer = dsv41_model_mod.DeepseekV4DecoderLayer(
        vllm_config,
        prefix="model.layers.0",
        topk_indices_buffer=None,
    )
    if expect_prefetch:
        assert isinstance(layer.weight_prefetch, LayerWeightPrefetch)
        assert layer.reduce_attn_in_boundary is True
        assert layer.attn.wo_b.reduce_results is False
    else:
        assert layer.weight_prefetch is None
        assert layer.reduce_attn_in_boundary is False
        assert layer.attn.wo_b.reduce_results is True
