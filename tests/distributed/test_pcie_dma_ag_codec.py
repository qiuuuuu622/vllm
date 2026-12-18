# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for VLLM_AG_PCIE_DMA_CODEC and Track C NVFP4 MoE AG wire codec."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
    dp_all_gather_widths,
)
from vllm.distributed.device_communicators.pcie_dma_ring import (
    PcieDmaRing,
    _normalize_ag_codec,
)
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
)
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    _NVFP4_MOE_AG_MIN_TOTAL_TOKENS,
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize_reference,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_ag_codec import (
    _dequant_nvfp4_ag_to_f32_cpu,
    nvfp4_ag_row_bytes,
    pack_bf16_to_nvfp4_ag,
    pack_mxfp8_to_nvfp4_ag,
    unpack_nvfp4_ag_to_humming_mxfp8,
)


def _dequant_humming_mxfp8(a1q: torch.Tensor, a1q_scale: torch.Tensor) -> torch.Tensor:
    rows, hidden = a1q.shape
    s_u8 = a1q_scale.contiguous().view(torch.uint8).reshape(rows, hidden // 32)
    exp_i32 = s_u8.to(torch.int32)
    scale_bits = torch.where(
        exp_i32 == 0, torch.full_like(exp_i32, 0x00400000), exp_i32 << 23
    )
    scales = scale_bits.view(torch.float32)
    return (
        a1q.to(torch.float32).reshape(rows, hidden // 32, 32) * scales.unsqueeze(-1)
    ).reshape(rows, hidden)


def _sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> tuple[float, float]:
    ref_f = ref.to(torch.float64).reshape(-1)
    err = ref_f - approx.to(torch.float64).reshape(-1)
    sig_p = float((ref_f * ref_f).sum().item())
    err_p = float((err * err).sum().item())
    sqnr = 10.0 * math.log10(sig_p / max(err_p, 1e-30))
    cos = float(
        torch.nn.functional.cosine_similarity(
            ref_f.unsqueeze(0), approx.to(torch.float64).reshape(1, -1)
        ).item()
    )
    return sqnr, cos


def _make_humming_quant_config() -> Any:
    return SimpleNamespace(
        w1_humming_config=SimpleNamespace(
            input_quant_mode=SimpleNamespace(
                should_quantize=True,
                has_group_scale=True,
                has_secondary_scale=False,
            ),
            a_dtype="float8e4m3",
            as_dtype="float8e8m0",
            input_scale_group_size=32,
        ),
        w1_hadamard_block_size=1,
        w1_input_scale=None,
        w1_input_scale_2=None,
    )


def test_env_and_compile_factor_registration(monkeypatch):
    assert "VLLM_AG_PCIE_DMA_CODEC" in COMPILE_FACTORS
    monkeypatch.delenv("VLLM_AG_PCIE_DMA_CODEC", raising=False)
    assert envs.VLLM_AG_PCIE_DMA_CODEC == ""
    for val in ("none", "bf16", "fp8_ring", "mxfp8_ring", "fp4_ring"):
        monkeypatch.setenv("VLLM_AG_PCIE_DMA_CODEC", val)
        assert val == envs.VLLM_AG_PCIE_DMA_CODEC
    monkeypatch.setenv("VLLM_AG_PCIE_DMA_CODEC", "invalid_codec")
    with pytest.raises(ValueError):
        _ = envs.VLLM_AG_PCIE_DMA_CODEC


def test_normalize_ag_codec_and_fallback_chain():
    for off in ("", "none", "bf16", "BF16"):
        assert _normalize_ag_codec(off) == ""
    assert _normalize_ag_codec("fp8_ring") == "fp8_ring"
    assert _normalize_ag_codec("mxfp8_ring") == "mxfp8_ring"
    assert _normalize_ag_codec("mx_ring") == "mxfp8_ring"
    assert _normalize_ag_codec("fp4_ring") == "fp4_ring"
    with pytest.raises(ValueError, match="Unsupported PCIe DMA all-gather codec"):
        _normalize_ag_codec("int4_ring")

    # Fallback on ValueError (unsupported fp4_ring -> mxfp8_ring).
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.ar_codec = "bf16"
    ring.rs_codec = "fp4_ring"
    ring.ag_codec = "fp4_ring"
    tried: list[dict[str, Any]] = []

    class _MockPcieValueErr:
        def DmaAllReduce(self, **kwargs):
            tried.append(dict(kwargs))
            if kwargs.get("ag_fp8") == "fp4_ring":
                raise ValueError("fp4_ring ag unsupported")
            return SimpleNamespace(**kwargs)

    rt = ring._init_dma_runtime(_MockPcieValueErr(), {"fp8": None})
    assert [t.get("ag_fp8") for t in tried] == ["fp4_ring", "mxfp8_ring"]
    assert ring.ag_codec == "mxfp8_ring"
    assert rt.ag_fp8 == "mxfp8_ring"

    # Fallback on TypeError (older FlashInfer lacking ag_fp8 kwarg).
    ring2 = PcieDmaRing.__new__(PcieDmaRing)
    ring2.ar_codec = "bf16"
    ring2.rs_codec = "fp4_ring"
    ring2.ag_codec = "mxfp8_ring"
    tried2: list[dict[str, Any]] = []

    class _MockPcieLegacy:
        def DmaAllReduce(self, **kwargs):
            tried2.append(dict(kwargs))
            if "ag_fp8" in kwargs:
                raise TypeError("unexpected keyword argument 'ag_fp8'")
            return SimpleNamespace(**kwargs)

    rt2 = ring2._init_dma_runtime(_MockPcieLegacy(), {"fp8": None})
    assert ring2.ag_codec == ""
    assert "ag_fp8" not in vars(rt2)
    assert tried2[-1].get("rs_fp8") == "fp4_ring"


def test_dispatch_signature_includes_ag_codec():
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.curves = {}
    ring.sharded_min_bytes = 256 << 10
    ring.all_reduce_min_bytes = 0
    ring.max_numel = 128 << 20
    ring.rs_codec = "fp4_ring"
    ring.ag_codec = ""
    ring.runtime = SimpleNamespace(
        topology_mode="hierarchical",
        _hier_auto_max_wire_bytes=12 << 20,
        stream_memops_mode="full",
        _stream_memops_flush=False,
        _pieces_override=2,
    )
    sig_off = ring.dispatch_signature()
    assert ":ag=" not in sig_off

    ring.ag_codec = "mxfp8_ring"
    sig_mx = ring.dispatch_signature()
    ring.ag_codec = "fp4_ring"
    sig_fp4 = ring.dispatch_signature()
    assert ":ag=mxfp8_ring" in sig_mx
    assert ":ag=fp4_ring" in sig_fp4
    assert sig_off != sig_mx != sig_fp4


def test_router_byte_exact_guard_uniform_and_ragged():
    calls: list[tuple[str, torch.dtype, tuple[int, ...], dict[str, Any]]] = []

    class _FakeRing:
        disabled = False
        sharded_min_bytes = 1024
        max_numel = 16 << 20
        shard_capacity = 4 << 20
        device = torch.device("cpu")
        curves: dict[str, Any] = {}

        def __init__(self, ag_codec: str) -> None:
            self.ag_codec = ag_codec

        def supports_sharded(self, inp, full_numel, *, min_bytes):
            return True

        def supports_ragged_sharded(self):
            return True

        def all_gather(self, inp, out=None, **kwargs):
            calls.append(("all_gather", inp.dtype, tuple(inp.shape), dict(kwargs)))
            return out

        def all_gatherv(self, inp, shard_bytes, out=None, **kwargs):
            calls.append(("all_gatherv", inp.dtype, tuple(inp.shape), dict(kwargs)))
            return out

    # With ag_codec active: genuine BF16 gets compressed=True; non-BF16 gets
    # compressed=False (NEVER lossily reinterpreted as BF16!).
    router = PcieCollectiveRouter(world_size=8, dma_ring=_FakeRing("mxfp8_ring"))
    bf16_in = torch.zeros((16, 128), dtype=torch.bfloat16)
    fp8_in = torch.zeros((16, 128), dtype=torch.float8_e4m3fn)
    u8_in = torch.zeros((16, 128), dtype=torch.uint8)
    i32_in = torch.zeros((16, 32), dtype=torch.int32)

    assert router._dma_gather_unchecked(bf16_in) is not None
    assert router._dma_gather_unchecked(fp8_in) is not None
    assert router._dma_gather_unchecked(u8_in) is not None
    assert router._dma_gather_unchecked(i32_in) is not None

    assert calls[0] == ("all_gather", torch.bfloat16, (16, 128), {"compressed": True})
    assert calls[1][3] == {"compressed": False}
    assert calls[2][3] == {"compressed": False}
    assert calls[3][3] == {"compressed": False}

    # Same strict guard for ragged dma_gatherv!
    calls.clear()
    sizes = [16, 32, 0, 16, 16, 16, 16, 16]
    assert router.dma_gatherv(bf16_in, sizes, TransportContext.SM_FREE) is not None
    assert router.dma_gatherv(fp8_in, sizes, TransportContext.SM_FREE) is not None
    assert router.dma_gatherv(u8_in, sizes, TransportContext.SM_FREE) is not None
    assert calls[0] == ("all_gatherv", torch.bfloat16, (16, 128), {"compressed": True})
    assert calls[1] == ("all_gatherv", torch.uint8, (16 * 128,), {"compressed": False})
    assert calls[2] == ("all_gatherv", torch.uint8, (16 * 128,), {"compressed": False})

    # With ag_codec="" (default): compressed kwarg omitted for backward compat.
    calls.clear()
    router_off = PcieCollectiveRouter(world_size=8, dma_ring=_FakeRing(""))
    assert router_off._dma_gather_unchecked(bf16_in) is not None
    assert router_off.dma_gatherv(bf16_in, sizes, TransportContext.SM_FREE) is not None
    assert calls[0][3] == {}
    assert calls[1][3] == {}


def test_nvfp4_ag_codec_exact_e2m1_ties_and_roundtrip():
    assert nvfp4_ag_row_bytes(5120) == 3200
    assert nvfp4_ag_row_bytes(5120) % 16 == 0
    with pytest.raises(ValueError):
        nvfp4_ag_row_bytes(100)

    # Exact midpoint tie-to-even test with scale = 1.0 (amax = 6.0).
    # Midpoints {0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00} must round to even
    # codes {0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0}.
    row = torch.zeros((1, 128), dtype=torch.bfloat16)
    test_vals = [
        6.0,
        -6.0,
        0.0,
        0.25,
        -0.25,
        0.75,
        -0.75,
        1.25,
        1.75,
        2.50,
        3.50,
        5.00,
        0.5,
        1.5,
        3.0,
        -4.0,
    ]
    row[0, :16] = torch.tensor(test_vals, dtype=torch.bfloat16)
    packed = pack_bf16_to_nvfp4_ag(row)
    assert packed.shape == (1, 80)
    decoded = _dequant_nvfp4_ag_to_f32_cpu(packed, 128)[0, :16].tolist()
    expected = [
        6.0,
        -6.0,
        0.0,
        0.0,
        0.0,
        1.0,
        -1.0,
        1.0,
        2.0,
        2.0,
        4.0,
        4.0,
        0.5,
        1.5,
        3.0,
        -4.0,
    ]
    assert decoded == expected

    # Zero-row edge case (ragged rank with 0 tokens).
    empty_bf16 = torch.empty((0, 5120), dtype=torch.bfloat16)
    p0 = pack_bf16_to_nvfp4_ag(empty_bf16)
    assert p0.shape == (0, 3200) and p0.dtype == torch.uint8
    u0, s0 = unpack_nvfp4_ag_to_humming_mxfp8(p0, 5120)
    assert u0.shape == (0, 5120) and u0.dtype == torch.float8_e4m3fn
    assert s0.shape == (0, 40) and s0.dtype == torch.int32


def test_nvfp4_ag_codec_sqnr_gaussian_and_dsv41_outliers():
    torch.manual_seed(42)
    rows, hidden = 256, 5120
    # 1. Gaussian (RMSNorm-normalized hidden states)
    x_gauss = torch.randn((rows, hidden), dtype=torch.bfloat16)
    # 2. DSv4.1-Flash-like outlier distribution (2% channels 15-30x)
    x_out = torch.randn((rows, hidden), dtype=torch.bfloat16)
    outlier_cols = torch.randperm(hidden)[: hidden // 50]
    scales_out = torch.empty(len(outlier_cols)).uniform_(15.0, 30.0).to(torch.bfloat16)
    x_out[:, outlier_cols] *= scales_out

    for name, x in (("gaussian", x_gauss), ("dsv41_outlier", x_out)):
        # Path A: BF16 -> NVFP4 -> Humming MXFP8
        p_bf16 = pack_bf16_to_nvfp4_ag(x)
        assert p_bf16.shape == (rows, 3200)
        q_a, s_a = unpack_nvfp4_ag_to_humming_mxfp8(p_bf16, hidden)
        assert q_a.dtype == torch.float8_e4m3fn and s_a.dtype == torch.int32
        assert s_a.shape == (rows, hidden // 128)
        rec_a = _dequant_humming_mxfp8(q_a, s_a)
        sqnr_a, cos_a = _sqnr_db(x, rec_a)
        assert sqnr_a >= 19.8, (
            f"{name} BF16->NVFP4->MXFP8 SQNR too low: {sqnr_a:.2f} dB"
        )
        assert cos_a >= 0.994, f"{name} BF16->NVFP4->MXFP8 cos too low: {cos_a:.6f}"

        # Path B: Pre-quantized mHC MXFP8 (uint8 + int32 scales) -> NVFP4 -> MXFP8
        mx_codes, mx_exp_u8 = mxfp8_quantize_reference(
            x.to(torch.float32).reshape(rows, hidden // 32, 32)
        )
        mx_codes = mx_codes.reshape(rows, hidden)
        p_u8 = pack_mxfp8_to_nvfp4_ag(mx_codes, mx_exp_u8)
        p_i32 = pack_mxfp8_to_nvfp4_ag(
            mx_codes, mx_exp_u8.contiguous().view(torch.int32)
        )
        assert torch.equal(p_u8, p_i32)
        q_b, s_b = unpack_nvfp4_ag_to_humming_mxfp8(p_u8, hidden)
        rec_b = _dequant_humming_mxfp8(q_b, s_b)
        sqnr_b, cos_b = _sqnr_db(x, rec_b)
        assert sqnr_b >= 19.5, (
            f"{name} MXFP8->NVFP4->MXFP8 SQNR too low: {sqnr_b:.2f} dB"
        )
        assert cos_b >= 0.994, f"{name} MXFP8->NVFP4->MXFP8 cos too low: {cos_b:.6f}"


def test_naive_dp_ep_nvfp4_moe_ag_threshold_and_spmd_consistency(monkeypatch):
    monkeypatch.setattr(naive_dp_ep, "moe_permute_unpermute_supported", lambda: True)
    qcfg = _make_humming_quant_config()
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=False, num_dispatchers=8
    )

    torch.manual_seed(7)
    rows, hidden = 64, 5120
    x_bf16 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    mx_codes, mx_exp_u8 = mxfp8_quantize_reference(
        x_bf16.to(torch.float32).reshape(rows, hidden // 32, 32)
    )
    mx_codes = mx_codes.reshape(rows, hidden)
    topk_w = torch.ones((rows, 6), dtype=torch.float32)
    topk_id = torch.zeros((rows, 6), dtype=torch.int32)

    # 1. Default ("") and "mxfp8_ring": keep existing zero-dequant MXFP8 path!
    for codec in ("", "mxfp8_ring"):
        monkeypatch.setenv("VLLM_AG_PCIE_DMA_CODEC", codec)
        prep = pf._prepare_local_inputs(
            mx_codes,
            qcfg,
            defer_input_quant=True,
            a1_scale=mx_exp_u8,
            total_tokens=16384,
        )
        assert prep.nvfp4_ag_hidden == 0
        assert prep.a1q.dtype == torch.float8_e4m3fn
        assert prep.a1q.shape == (rows, hidden)
        assert prep.scales is not None and len(prep.scales) == 1
        assert prep.scales[0].dtype == torch.int32

    # 2. "fp4_ring" below collective threshold (decode: total_tokens=256 < 512):
    # MUST stay exact MXFP8 with zero transcode overhead!
    monkeypatch.setenv("VLLM_AG_PCIE_DMA_CODEC", "fp4_ring")
    prep_decode = pf._prepare_local_inputs(
        mx_codes,
        qcfg,
        defer_input_quant=True,
        a1_scale=mx_exp_u8,
        total_tokens=_NVFP4_MOE_AG_MIN_TOTAL_TOKENS - 1,
    )
    assert prep_decode.nvfp4_ag_hidden == 0
    assert prep_decode.a1q.dtype == torch.float8_e4m3fn
    assert prep_decode.scales is not None

    # 3. "fp4_ring" at/above collective threshold (prefill: total_tokens >= 512):
    # Compresses MXFP8 -> [rows, 3200] uint8 with NO extra scales tensor (-39.4% wire)!
    dispatched_calls: list[tuple[torch.Tensor, list[torch.Tensor] | None]] = []

    class _FakeEpGroup:
        def __init__(self, sizes: list[int]) -> None:
            self._sizes = sizes
            self.device_communicator = SimpleNamespace(
                all2all_manager=SimpleNamespace(
                    get_comm_group_and_sizes=lambda n, is_sequence_parallel=False: (
                        None,
                        self._sizes,
                    )
                )
            )

        def dispatch(
            self,
            a1q: torch.Tensor,
            tw: torch.Tensor,
            tid: torch.Tensor,
            *,
            is_sequence_parallel: bool = False,
            extra_tensors: list[torch.Tensor] | None = None,
        ):
            dispatched_calls.append((a1q, extra_tensors))
            if extra_tensors is None:
                return a1q, tw, tid
            return a1q, tw, tid, extra_tensors

    monkeypatch.setattr(naive_dp_ep, "get_ep_group", lambda: _FakeEpGroup([64] * 8))
    a1q_out, a1q_scale_out, _, _, _ = pf.prepare(
        mx_codes,
        topk_w,
        topk_id,
        num_experts=400,
        expert_map=None,
        apply_router_weight_on_input=False,
        quant_config=qcfg,
        defer_input_quant=True,
        a1_scale=mx_exp_u8,
    )
    assert len(dispatched_calls) == 1
    sent_a1q, sent_extras = dispatched_calls[0]
    assert sent_a1q.dtype == torch.uint8 and sent_a1q.shape == (rows, 3200)
    assert sent_extras is None  # scales packed inside wire payload!
    assert a1q_out.dtype == torch.float8_e4m3fn and a1q_out.shape == (rows, hidden)
    assert a1q_scale_out is not None
    assert a1q_scale_out.dtype == torch.int32 and a1q_scale_out.shape == (rows, 40)
    sqnr, cos = _sqnr_db(x_bf16, _dequant_humming_mxfp8(a1q_out, a1q_scale_out))
    assert sqnr >= 19.5 and cos >= 0.994

    # 4. Ragged SPMD consistency: rank with 0 local tokens when collective
    # total_tokens=2048 STILL emits [0, 3200] uint8 with extra_tensors=None!
    dispatched_calls.clear()
    monkeypatch.setattr(
        naive_dp_ep, "get_ep_group", lambda: _FakeEpGroup([0, 2048, 0, 0, 0, 0, 0, 0])
    )
    empty_mx = torch.empty((0, hidden), dtype=torch.float8_e4m3fn)
    empty_s = torch.empty((0, hidden // 32), dtype=torch.uint8)
    empty_tw = torch.empty((0, 6), dtype=torch.float32)
    empty_tid = torch.empty((0, 6), dtype=torch.int32)
    a1q_0, scale_0, _, _, _ = pf.prepare(
        empty_mx,
        empty_tw,
        empty_tid,
        num_experts=400,
        expert_map=None,
        apply_router_weight_on_input=False,
        quant_config=qcfg,
        defer_input_quant=True,
        a1_scale=empty_s,
    )
    assert dispatched_calls[0][0].shape == (0, 3200)
    assert dispatched_calls[0][0].dtype == torch.uint8
    assert dispatched_calls[0][1] is None
    assert a1q_0.shape == (0, hidden) and scale_0.shape == (0, 40)

    # 5. BF16 input fallback (e.g. MHC_FUSE_MXFP8=0) produces identical wire format.
    prep_bf16 = pf._prepare_local_inputs(
        x_bf16, qcfg, defer_input_quant=True, a1_scale=None, total_tokens=16384
    )
    assert prep_bf16.nvfp4_ag_hidden == hidden
    assert prep_bf16.a1q.shape == (rows, 3200) and prep_bf16.a1q.dtype == torch.uint8
    assert prep_bf16.scales is None
    u_bf16, s_bf16, _, _ = pf._unwrap_gathered_inputs(
        [prep_bf16.a1q, topk_w, topk_id], prep_bf16, qcfg
    )
    assert u_bf16.shape == (rows, hidden) and s_bf16.shape == (rows, 40)


def test_dp_all_gather_widths_includes_fp4_only_when_enabled(monkeypatch):
    model = SimpleNamespace(
        config=SimpleNamespace(num_experts_per_tok=6),
        modules=lambda: [],
    )
    monkeypatch.delenv("VLLM_AG_PCIE_DMA_CODEC", raising=False)
    w_off = dp_all_gather_widths([model], torch.bfloat16, 5120)
    # 3200 + 2 * 32 = 3264 bytes -> 1632 BF16 elems
    assert 1632 not in w_off

    monkeypatch.setenv("VLLM_AG_PCIE_DMA_CODEC", "fp4_ring")
    w_fp4 = dp_all_gather_widths([model], torch.bfloat16, 5120)
    assert 1632 in w_fp4
