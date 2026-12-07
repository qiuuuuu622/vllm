# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import csv
import os
from types import SimpleNamespace

import pytest
import torch

from vllm._aiter_ops import (
    _KIMIK3_SITUV2_M128_FMOE_CSV_HEADER,
    _KIMIK3_SITUV2_M128_FMOE_CSV_ROW,
    _kimik3_situv2_m128_config_file,
    _rocm_aiter_fused_moe_impl,
    _should_use_kimik3_situv2_m128_override,
)


def _dummy_args(m: int = 128) -> dict:
    fp4x2 = getattr(torch, "float4_e2m1fn_x2", None)
    assert fp4x2 is not None
    return {
        "hidden_states": torch.empty((m, 3584), dtype=torch.bfloat16, device="meta"),
        "w1": torch.empty((896, 768, 1792), dtype=fp4x2, device="meta"),
        "w2": torch.empty((896, 3584, 192), dtype=fp4x2, device="meta"),
        "topk_ids": torch.empty((m, 16), dtype=torch.int32, device="meta"),
        "has_shared_expert": False,
        "expert_mask": None,
        "doweight_stage1": False,
        "w1_scale": torch.empty((1,), dtype=torch.uint8, device="meta"),
        "w2_scale": torch.empty((1,), dtype=torch.uint8, device="meta"),
        "a1_scale": None,
        "a2_scale": None,
        "num_local_tokens": None,
        "output_dtype": torch.bfloat16,
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "gate_mode": "separated",
        "bias1": None,
        "bias2": None,
        "q_dtype_a": fp4x2,
    }


def test_kimik3_situv2_m128_config_file_roundtrip() -> None:
    """Generated 1-row override CSV matches AITER's 22-column config_file schema."""
    header = next(csv.reader([_KIMIK3_SITUV2_M128_FMOE_CSV_HEADER]))
    row = next(csv.reader([_KIMIK3_SITUV2_M128_FMOE_CSV_ROW]))
    assert len(header) == 22
    assert len(row) == len(header)
    by_col = dict(zip(header, row))
    assert by_col["gfx"] == "gfx950"
    assert by_col["cu_num"] == "256"
    assert by_col["token"] == "128"
    assert by_col["shared_expert_id"] == "895"
    assert by_col["gate_mode"] == "GateMode.SEPARATED"
    assert by_col["block_m"] == "16"
    assert by_col["ksplit"] == "0"
    assert (
        by_col["kernelName1"]
        == "flydsl_mxmoe_g1_a4w4_16x256x256_f16in_hpf_nt_situv2_xcd2"
    )
    assert (
        by_col["kernelName2"]
        == "flydsl_moe2_layout_afp4_wfp4_bf16_t16x256x128_atomic_nt_sbm16"
    )

    path = _kimik3_situv2_m128_config_file()
    assert os.path.isfile(path)
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["block_m"] == "16"


def test_kimik3_situv2_m128_override_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard checks accept only Kimi-K3.1 gfx950 256-CU M in (64, 128] a4w4."""
    if getattr(torch, "float4_e2m1fn_x2", None) is None:
        pytest.skip("torch.float4_e2m1fn_x2 unavailable")

    fake_aiter = SimpleNamespace(
        ActivationType=SimpleNamespace(Situv2=10, Silu=1),
        QuantType=SimpleNamespace(per_1x32=5, No=0),
    )
    monkeypatch.setitem(__import__("sys").modules, "aiter", fake_aiter)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)
    monkeypatch.setattr("vllm._aiter_ops._get_aiter_cu_num", lambda: 256)
    monkeypatch.setattr(
        "vllm._aiter_ops._aiter_fused_moe_impl_supports_config_file", lambda: True
    )
    monkeypatch.setattr("vllm._aiter_ops.envs.VLLM_BATCH_INVARIANT", False)
    monkeypatch.delenv("AITER_CONFIG_FMOE", raising=False)
    monkeypatch.delenv("AITER_SITUV2_A4W4_FP8_INTER", raising=False)
    monkeypatch.setenv("AITER_SITUV2_A4W4", "1")
    monkeypatch.delenv("AITER_SITUV2_A8W4", raising=False)

    def _call(**overrides) -> bool:
        kwargs = _dummy_args(overrides.pop("m", 128))
        kwargs.setdefault("activation", fake_aiter.ActivationType.Situv2)
        kwargs.setdefault("quant_type", fake_aiter.QuantType.per_1x32)
        kwargs.update(overrides)
        return _should_use_kimik3_situv2_m128_override(
            kwargs.pop("hidden_states"),
            kwargs.pop("w1"),
            kwargs.pop("w2"),
            kwargs.pop("topk_ids"),
            **kwargs,
        )

    assert _call(m=65)
    assert _call(m=96)
    assert _call(m=128)
    assert _call(m=128, q_dtype_a=None)
    assert _call(m=128, gate_mode="")
    assert _call(m=128, output_dtype=None)

    # Out-of-bucket token counts stay on AITER defaults.
    assert not _call(m=64)
    assert not _call(m=129)
    assert not _call(m=256)

    # Structural / mode / env vetoes.
    assert not _call(has_shared_expert=True)
    assert not _call(doweight_stage1=True)
    assert not _call(gate_mode="interleave")
    assert not _call(hidden_pad=128)
    assert not _call(intermediate_pad=64)
    assert not _call(activation=fake_aiter.ActivationType.Silu)
    assert not _call(quant_type=fake_aiter.QuantType.No)
    assert not _call(
        topk_ids=torch.empty((128, 8), dtype=torch.int32, device="meta"),
    )

    monkeypatch.setenv("AITER_CONFIG_FMOE", "/tmp/custom.csv")
    assert not _call()
    monkeypatch.delenv("AITER_CONFIG_FMOE")

    monkeypatch.setenv("AITER_SITUV2_A4W4_FP8_INTER", "1")
    assert not _call()
    monkeypatch.delenv("AITER_SITUV2_A4W4_FP8_INTER")

    monkeypatch.setenv("AITER_SITUV2_A8W4", "1")
    assert not _call(q_dtype_a=None)
    monkeypatch.delenv("AITER_SITUV2_A8W4")

    monkeypatch.setattr("vllm._aiter_ops.envs.VLLM_BATCH_INVARIANT", True)
    assert not _call()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_kimik3_situv2_m128_gpu_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M=128 routes to bm16 inline-quant without fused_mx_quant_moe_sort,
    matches default AITER fused_moe numerically, and captures in a CUDA graph."""
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")

    pytest.importorskip("aiter")
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    if getattr(ActivationType, "Situv2", None) is None:
        pytest.skip("AITER build lacks ActivationType.Situv2")

    monkeypatch.delenv("AITER_CONFIG_FMOE", raising=False)
    monkeypatch.setenv("AITER_SITUV2_A4W4", "1")
    monkeypatch.delenv("AITER_SITUV2_A8W4", raising=False)
    monkeypatch.delenv("AITER_SITUV2_A4W4_FP8_INTER", raising=False)

    torch.manual_seed(23)
    device = torch.device("cuda")
    m, h, inter, e, topk = 128, 3584, 384, 896, 16

    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    # Generate shuffled MXFP4 weights directly on GPU in the exact AITER layout.
    w1_raw = torch.randint(
        0, 256, (e, inter * 2, h // 2), dtype=torch.uint8, device=device
    ).view(dtypes.fp4x2)
    w2_raw = torch.randint(
        0, 256, (e, h, inter // 2), dtype=torch.uint8, device=device
    ).view(dtypes.fp4x2)
    w1 = shuffle_weight(w1_raw, layout=(16, 16))
    w2 = shuffle_weight(w2_raw, layout=(16, 16))
    w1_s_raw = torch.randint(
        118, 132, (e, inter * 2, h // 32), dtype=torch.uint8, device=device
    ).view(dtypes.fp8_e8m0)
    w2_s_raw = torch.randint(
        118, 132, (e, h, inter // 32), dtype=torch.uint8, device=device
    ).view(dtypes.fp8_e8m0)
    w1_scale = fp4_utils.e8m0_shuffle(
        w1_s_raw.reshape(e * inter * 2, h // 32)
    ).reshape(e, -1)
    w2_scale = fp4_utils.e8m0_shuffle(w2_s_raw.reshape(e * h, inter // 32)).reshape(
        e, -1
    )

    topk_ids = torch.randint(0, e, (m, topk), dtype=torch.int32, device=device)
    topk_weights = torch.softmax(
        torch.randn((m, topk), dtype=torch.float32, device=device), dim=-1
    )

    ref = fused_moe(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        dtype=torch.bfloat16,
        gate_mode="separated",
        beta=1.0,
        linear_beta=1.0,
        quant_dtype_a=dtypes.fp4x2,
    )
    cand = _rocm_aiter_fused_moe_impl(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation_method=ActivationType.Situv2.value,
        quant_method=QuantType.per_1x32.value,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        output_dtype=torch.bfloat16,
        gate_mode="separated",
        beta=1.0,
        linear_beta=1.0,
        q_dtype_a=dtypes.fp4x2,
    )
    torch.cuda.synchronize()

    cos = torch.nn.functional.cosine_similarity(
        ref.float().flatten(), cand.float().flatten(), dim=0
    ).item()
    assert cos >= 0.9999, f"Expected cosine similarity >= 0.9999, got {cos}"

    # Verify the bm16 inline-quant stage1 kernel runs and separate quant is gone.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        _ = _rocm_aiter_fused_moe_impl(
            x,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation_method=ActivationType.Situv2.value,
            quant_method=QuantType.per_1x32.value,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            output_dtype=torch.bfloat16,
            gate_mode="separated",
            beta=1.0,
            linear_beta=1.0,
            q_dtype_a=dtypes.fp4x2,
        )
        torch.cuda.synchronize()
    kernel_names = [e.key for e in prof.key_averages()]
    assert not any("fused_mx_quant_moe_sort" in n for n in kernel_names), kernel_names
    assert any("bm16" in n and "situv2" in n for n in kernel_names), kernel_names

    # Verify CUDA graph capture + replay.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cand_g = _rocm_aiter_fused_moe_impl(
            x,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation_method=ActivationType.Situv2.value,
            quant_method=QuantType.per_1x32.value,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            output_dtype=torch.bfloat16,
            gate_mode="separated",
            beta=1.0,
            linear_beta=1.0,
            q_dtype_a=dtypes.fp4x2,
        )
    g.replay()
    torch.cuda.synchronize()
    cos_g = torch.nn.functional.cosine_similarity(
        cand_g.float().flatten(), cand.float().flatten(), dim=0
    ).item()
    assert cos_g >= 0.99999, f"Expected CUDA graph cosine >= 0.99999, got {cos_g}"
