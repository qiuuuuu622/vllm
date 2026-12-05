# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 decode L2 weight prefetch and sharded Engram gate."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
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
from vllm.model_executor.kernels.linear.decode_gemv import (
    _DECODE_GEMV_BLOCKS_BUFFER,
    _DECODE_GEMV_SCALES_BUFFER,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.modelopt import KMxfp8Static
from vllm.models.deepseek_v41.amd import engram as rocm_engram_ops
from vllm.models.deepseek_v41.amd.engram import RocmEngram
from vllm.models.deepseek_v41.common import engram as engram_ops
from vllm.models.deepseek_v41.common.engram import ROW_PARALLEL_WKV_MAX_ROWS, Engram
from vllm.models.deepseek_v41.nvidia.ops import weight_prefetch as wp
from vllm.models.deepseek_v41.nvidia.ops.weight_prefetch import (
    GEMV_MAX_ROWS,
    LayerWeightPrefetch,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.engram.prefetch import (
    prefetchable,
)
from vllm.platforms import current_platform


@dataclass
class _FakePackedLeaf:
    values: torch.Tensor
    scales: torch.Tensor


@dataclass
class _FakePackedWeight:
    weight: _FakePackedLeaf
    out_features: int


class _FakeLinearWithGemvAndPacked(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(0), requires_grad=False)
        self.bias = nn.Parameter(torch.randn(16), requires_grad=False)
        gemv_blocks = torch.randn(32, 32)
        gemv_scales = torch.randn(32, 2)
        packed_vals = torch.randn(64, 32)
        packed_scales = torch.randn(64, 2)
        self.register_buffer(_DECODE_GEMV_BLOCKS_BUFFER, gemv_blocks, persistent=False)
        self.register_buffer(_DECODE_GEMV_SCALES_BUFFER, gemv_scales, persistent=False)
        self.register_buffer("_b12x_mxfp8_packed_weight__values", packed_vals, False)
        self.register_buffer("_b12x_mxfp8_packed_weight__scales", packed_scales, False)
        self.decode_gemv = SimpleNamespace(blocks=gemv_blocks, scales=gemv_scales)
        self.b12x_mxfp8_packed_weight = _FakePackedWeight(
            weight=_FakePackedLeaf(values=packed_vals, scales=packed_scales),
            out_features=64,
        )


class _FakePlainModule(nn.Module):
    extra_buf: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(16, 16), requires_grad=False)
        self.register_buffer("extra_buf", torch.randn(8, 8), persistent=False)
        self.register_buffer(_DECODE_GEMV_BLOCKS_BUFFER, torch.randn(4, 4), False)
        self.register_buffer(_DECODE_GEMV_SCALES_BUFFER, torch.randn(4, 1), False)


class _FakeRoutedExperts(RoutedExperts):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.weight = nn.Parameter(torch.randn(16, 16), requires_grad=False)


def _patch_cpu_cuda_tensor_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wp, "_in_device_memory", lambda _addr: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))


def test_weight_prefetch_selects_gemv_vs_b12x_packed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cpu_cuda_tensor_filter(monkeypatch)
    linear = _FakeLinearWithGemvAndPacked()
    plain = _FakePlainModule()
    routed = _FakeRoutedExperts()

    gemv_tensors = list(wp._resident([linear, plain, routed], prefer_decode_gemv=True))
    packed_tensors = list(
        wp._resident([linear, plain, routed], prefer_decode_gemv=False)
    )

    gemv_ptrs = {t.data_ptr() for t in gemv_tensors}
    packed_ptrs = {t.data_ptr() for t in packed_tensors}

    # GEMV mode prefetches decode_gemv copies (not b12x packed weights or routed).
    assert linear.decode_gemv.blocks.data_ptr() in gemv_ptrs
    assert linear.decode_gemv.scales.data_ptr() in gemv_ptrs
    assert linear.b12x_mxfp8_packed_weight.weight.values.data_ptr() not in gemv_ptrs
    assert routed.weight.data_ptr() not in gemv_ptrs

    # Packed mode prefetches b12x packed weights + bias (not decode_gemv buffers).
    assert linear.b12x_mxfp8_packed_weight.weight.values.data_ptr() in packed_ptrs
    assert linear.b12x_mxfp8_packed_weight.weight.scales.data_ptr() in packed_ptrs
    assert linear.bias.data_ptr() in packed_ptrs
    assert linear.decode_gemv.blocks.data_ptr() not in packed_ptrs
    assert linear.decode_gemv.scales.data_ptr() not in packed_ptrs

    # Plain modules exclude stale _decode_gemv_* buffers in both modes.
    blocks_buf = plain._buffers[_DECODE_GEMV_BLOCKS_BUFFER]
    scales_buf = plain._buffers[_DECODE_GEMV_SCALES_BUFFER]
    assert blocks_buf is not None and scales_buf is not None
    assert plain.weight.data_ptr() in packed_ptrs
    assert plain.extra_buf.data_ptr() in packed_ptrs
    assert blocks_buf.data_ptr() not in packed_ptrs
    assert scales_buf.data_ptr() not in packed_ptrs


def test_weight_prefetch_launch_routes_gemv_and_packed_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cpu_cuda_tensor_filter(monkeypatch)
    linear = _FakeLinearWithGemvAndPacked()
    plain = _FakePlainModule()

    launches: list[tuple[str, int]] = []

    class _FakeL2Prefetch:
        def __init__(self, tensors, device) -> None:
            self.tensors = list(tensors)
            self.device = device
            self.nbytes = sum(t.numel() * t.element_size() for t in self.tensors)
            self.tag = f"n={len(self.tensors)},b={self.nbytes}"

        def launch(self) -> None:
            launches.append((self.tag, self.nbytes))

    class _FakeStream:
        def wait_stream(self, _other) -> None:
            pass

    monkeypatch.setattr(wp, "L2Prefetch", _FakeL2Prefetch)
    monkeypatch.setattr(wp, "_side_stream", lambda _dev: _FakeStream())
    monkeypatch.setattr(wp, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setenv("VLLM_DSV41_L2_PREFETCH_MAX_ROWS", "288")

    prefetch = LayerWeightPrefetch([linear], [plain])
    assert prefetch.max_rows == 288

    prefetch.launch("attention", GEMV_MAX_ROWS)
    prefetch.launch("attention", GEMV_MAX_ROWS + 1)
    prefetch.launch("ffn", GEMV_MAX_ROWS)
    prefetch.launch("ffn", GEMV_MAX_ROWS + 1)

    assert prefetch.tables is not None and prefetch.packed_tables is not None
    # Attention has distinct gemv vs b12x packed tables; plain ffn deduplicates.
    assert prefetch.tables["attention"] is not prefetch.packed_tables["attention"]
    assert prefetch.tables["ffn"] is prefetch.packed_tables["ffn"]
    assert launches[0][1] == prefetch.tables["attention"].nbytes
    assert launches[1][1] == prefetch.packed_tables["attention"].nbytes
    assert launches[0][1] != launches[1][1]
    assert launches[2] == launches[3]

    # Env override to 0 disables prefetch without changing construction.
    monkeypatch.setenv("VLLM_DSV41_L2_PREFETCH_MAX_ROWS", "0")
    assert LayerWeightPrefetch([linear], [plain]).max_rows == 0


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
    monkeypatch.setenv("VLLM_DSV41_L2_PREFETCH_MAX_ROWS", "128")
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_SHARD_WKV", "0")
    factors = envs.compile_factors()
    assert factors["VLLM_DSV41_L2_PREFETCH_MAX_ROWS"] == 128
    assert factors["VLLM_DSV41_ENGRAM_SHARD_WKV"] is False
    # Touch engram_ops import so module-level Triton kernels stay importable.
    assert engram_ops._engram_gate_partials_kernel is not None
    assert engram_ops._engram_gate_finish_kernel is not None
