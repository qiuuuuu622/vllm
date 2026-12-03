# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable tests for SM120 Humming MoE warmup (`humming_warmup.py`)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    indexed_activation_quant as iaq,
)
from vllm.model_executor.warmup import humming_warmup as hw


def test_indexed_gated_activation_kernels_do_not_specialize_num_rows() -> None:
    """`num_rows` must be unspecialized so Triton does not recompile per
    divisibility class during live prefill chunks."""
    for kernel in (
        iaq._indexed_gated_activation_mxfp8_kernel,
        iaq._indexed_gated_activation_bf16_kernel,
    ):
        do_not_spec = getattr(kernel, "do_not_specialize", None)
        if do_not_spec is None:
            continue
        assert "num_rows" in do_not_spec


def test_reachable_tuning_bucket_samples_covers_intermediate_buckets() -> None:
    """Every distinct tuning bucket up to `max_valid_shape_m` gets a sample
    (including intermediate buckets like `BM=64` between `BM=48` and `BM=80`)."""
    tuning = [
        [0, 512, {"block_shape": [16, 256, 128]}],
        [512, 2048, {"block_shape": [16, 256, 128]}],  # duplicate config
        [2048, 16384, {"block_shape": [48, 256, 128]}],
        [16384, 45056, {"block_shape": [64, 256, 128]}],
        [45056, 131072, {"block_shape": [80, 256, 128]}],
        [131072, 262144, {"block_shape": [96, 256, 128]}],  # unreachable
    ]
    samples = hw.reachable_tuning_bucket_samples(tuning, max_valid_shape_m=49152)
    assert samples == [(512, 16), (16384, 48), (45056, 64), (49152, 80)]
    assert hw.reachable_tuning_bucket_samples(tuning, max_valid_shape_m=0) == []


@pytest.mark.parametrize(
    ("quantize_mxfp8", "hidden_dim", "expected_kernel"),
    [
        (True, 288, iaq._indexed_gated_activation_mxfp8_kernel),
        (True, 512, iaq._indexed_gated_activation_mxfp8_kernel),
        (False, 288, iaq._indexed_gated_activation_bf16_kernel),
        (False, 512, iaq._indexed_gated_activation_bf16_kernel),
    ],
)
def test_build_indexed_activation_warmup_jobs_covers_rows_per_cta(
    quantize_mxfp8: bool,
    hidden_dim: int,
    expected_kernel: object,
) -> None:
    spec = hw.IndexedActivationWarmupSpec(
        hidden_dim=hidden_dim,
        quantize_mxfp8=quantize_mxfp8,
        params=(False, 0.0, 1.0, 0.0),
        has_expert_map=False,
        input_dtype=torch.bfloat16,
    )
    jobs = hw.build_indexed_activation_warmup_jobs(spec)

    # 3 ROWS_PER_CTA (1,2,4) x 2 id dtypes (i32,i64) x 2 alignments (T,F) = 12.
    assert len(jobs) == 12
    assert all(fn is expected_kernel for fn, _ in jobs)
    assert {kw["ROWS_PER_CTA"] for _, kw in jobs} == {1, 2, 4}
    assert {kw["N"] for _, kw in jobs} == {hidden_dim}
    assert {kw["topk_ids_ptr"].dtype for _, kw in jobs} == {torch.int32, torch.int64}
    assert {kw["topk_ids_ptr"].aligned for _, kw in jobs} == {True, False}
    if quantize_mxfp8:
        expected_groups = hidden_dim // 32
        assert {kw["NUM_GROUPS"] for _, kw in jobs} == {expected_groups}
    else:
        assert all("BLOCK_N" in kw for _, kw in jobs)


def test_humming_warmup_deduplicates_and_compiles_triton_and_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeHummingIndexedExperts:
        def __init__(self, intermediate: int) -> None:
            self.moe_config = SimpleNamespace(
                activation=MoEActivation.SILU,
                intermediate_size_per_partition=intermediate,
                hidden_dim=5120,
                experts_per_token=6,
                in_dtype=torch.bfloat16,
            )
            self.activation_config = ApplyMoEActivationConfig()
            self.quant_config = SimpleNamespace(w2_hadamard_block_size=None)
            self.humming_configs = {"w2": SimpleNamespace(id=intermediate)}
            self.num_experts = 64
            self.global_num_experts = 64
            self.compute_config_str = '{"gemm_type":"indexed"}'
            self.w13_tuning_config = [[0, 49152, {"block_shape": [64, 128, 256]}]]
            self.w2_tuning_config = [
                [0, 16384, {"block_shape": [48, 256, 128]}],
                [16384, 45056, {"block_shape": [64, 256, 128]}],
                [45056, 131072, {"block_shape": [80, 256, 128]}],
            ]
            self.w13_tuning_config_str = "w13"
            self.w2_tuning_config_str = "w2"

    # Two identical layers in target + one distinct width in draft model.
    e_dup1 = FakeHummingIndexedExperts(288)
    e_dup2 = FakeHummingIndexedExperts(288)
    e_draft = FakeHummingIndexedExperts(512)

    def make_layer(experts: FakeHummingIndexedExperts) -> SimpleNamespace:
        return SimpleNamespace(
            activation=MoEActivation.SILU,
            quant_method=SimpleNamespace(
                moe_kernel=SimpleNamespace(fused_experts=experts)
            ),
            w13_weight=torch.empty(1),  # CPU tensor skips GPU launch in bucket test
            w2_weight=torch.empty(1),
        )

    worker = SimpleNamespace(
        get_model=lambda: SimpleNamespace(
            modules=lambda: iter([make_layer(e_dup1), make_layer(e_dup2)])
        ),
        get_draft_model=lambda: SimpleNamespace(
            modules=lambda: iter([make_layer(e_draft)])
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192,
            max_num_scheduled_tokens=16384,
        ),
    )

    compiled: list[tuple[str, int, int]] = []

    class FakeKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def run(self, *, grid, warmup, **kwargs):
            assert grid == (1,) and warmup is True
            compiled.append((self.tag, kwargs["N"], kwargs["ROWS_PER_CTA"]))

    fake_mxfp8 = FakeKernel("mxfp8")
    fake_bf16 = FakeKernel("bf16")

    monkeypatch.setattr(
        hw,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda family: family == 120,
        ),
    )
    monkeypatch.setattr(hw, "has_humming", lambda: True)
    monkeypatch.setattr(hw, "HAS_TRITON", True)
    monkeypatch.setattr(
        hw,
        "_iter_humming_indexed_layers",
        lambda models: [
            (layer, layer.quant_method.moe_kernel.fused_experts)
            for model in models
            if model is not None
            for layer in model.modules()
        ],
    )
    monkeypatch.setattr(
        hw,
        "resolve_indexed_activation_quant",
        lambda cfg, *args, **kwargs: iaq.IndexedActivationQuantPlan(
            params=(False, 0.0, 1.0, 0.0),
            quantize_mxfp8=(kwargs["hidden_dim"] == 288),
        ),
    )
    monkeypatch.setattr(hw, "_indexed_gated_activation_mxfp8_kernel", fake_mxfp8)
    monkeypatch.setattr(hw, "_indexed_gated_activation_bf16_kernel", fake_bf16)
    monkeypatch.setattr(hw, "compile_triton_warmup", lambda fn, n: fn())

    bucket_calls: list[int] = []

    def fake_warm_buckets(layers: object, max_tokens: int) -> int:
        bucket_calls.append(max_tokens)
        return 4

    monkeypatch.setattr(hw, "_warm_humming_indexed_buckets", fake_warm_buckets)

    hw.humming_warmup(worker)  # type: ignore[arg-type]

    # Deduplicated to 2 specs (mxfp8 N=288 and bf16 N=512), 12 jobs each = 24.
    assert len(compiled) == 24
    assert {(tag, n, r) for tag, n, r in compiled} == {
        ("mxfp8", 288, 1),
        ("mxfp8", 288, 2),
        ("mxfp8", 288, 4),
        ("bf16", 512, 1),
        ("bf16", 512, 2),
        ("bf16", 512, 4),
    }
    assert bucket_calls == [16384]


def test_humming_warmup_skips_non_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False
    monkeypatch.setattr(
        hw,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda family: False,
        ),
    )
    monkeypatch.setattr(hw, "has_humming", lambda: True)
    monkeypatch.setattr(
        hw,
        "_iter_humming_indexed_layers",
        lambda models: (_ for _ in ()).throw(AssertionError("should skip")),
    )
    worker = SimpleNamespace(get_model=lambda: None, get_draft_model=lambda: None)
    hw.humming_warmup(worker)  # type: ignore[arg-type]
    assert not called


def test_warm_tuning_buckets_deduplicates_and_launches_w13_then_w2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `HummingIndexedExperts.warm_tuning_buckets` runs `w13` before `w2`
    using `moe_config.hidden_dim` and records each launched bucket in `seen`."""
    from vllm.model_executor.layers.fused_moe.experts import (
        fused_humming_moe as fhm,
    )

    calls: list[tuple[str, int, int]] = []

    class FakeExperts(fhm.HummingIndexedExperts):
        def __init__(self) -> None:
            self.moe_config = SimpleNamespace(
                experts_per_token=6,
                hidden_dim=64,
                in_dtype=torch.bfloat16,
            )  # type: ignore[assignment]
            self.activation_config = ApplyMoEActivationConfig()
            self.quant_config = SimpleNamespace(w2_hadamard_block_size=None)  # type: ignore[assignment]
            self.humming_configs = {"w13": SimpleNamespace(), "w2": SimpleNamespace()}  # type: ignore[assignment]
            self.global_num_experts = 8
            self.compute_config_str = "{}"
            self.w13_tuning_config_str = "w13_cfg"
            self.w2_tuning_config_str = "w2_cfg"

        def _workspace_shapes(self, M, topk, activation):
            return ((M * topk * 64,), (M * topk * 64,), (M, 64))

        def prepare_buffers(self, ws1, ws2, M, topk, activation):
            return {
                "gate_up_output": torch.zeros((M * topk, 32), dtype=torch.bfloat16),
                "quanted_down_input": torch.zeros((M * topk, 16), dtype=torch.bfloat16),
                "down_output": torch.zeros((M * topk, 64), dtype=torch.bfloat16),
            }

        def process_input(  # type: ignore[override]
            self, sub, inputs, quanted_input=None, **kwargs
        ):
            return inputs, None, None

        def humming_forward(self, sub, **kwargs):  # type: ignore[override]
            calls.append((sub, int(kwargs["valid_shape_m"]), int(kwargs["top_k"])))
            return kwargs["outputs"]

    monkeypatch.setattr(
        fhm,
        "moe_align_block_size",
        lambda **kw: (torch.zeros(1), torch.zeros(1), torch.tensor(kw["block_size"])),
    )
    monkeypatch.setattr(iaq, "resolve_indexed_activation_quant", lambda *a, **kw: None)

    experts = FakeExperts()
    seen: set[tuple[object, ...]] = set()
    pending = {
        "w13": (("w13",), [(512, 16), (45056, 64)]),
        "w2": (("w2",), [(16384, 48), (45056, 64), (49152, 80)]),
    }
    w = torch.zeros((8, 16), dtype=torch.bfloat16)
    n = experts.warm_tuning_buckets(w, w, MoEActivation.SILU, None, pending, seen)
    assert n == 5 and len(seen) == 5
    assert calls == [
        ("w13", 512, 6),
        ("w13", 45056, 6),
        ("w2", 16384, 1),
        ("w2", 45056, 1),
        ("w2", 49152, 1),
    ]


def test_humming_warmup_skips_freed_draft_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`prefill_context_kv_only` frees draft weights via `new_empty(0)` (1D,
    0-element CUDA tensors); warmup must skip them for both Triton compilation
    and GEMM bucket launches."""
    freed = torch.empty(0, dtype=torch.int32)
    live_w = torch.zeros((4, 8, 16), dtype=torch.int32)

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    freed_cuda = freed.as_subclass(FakeCudaTensor)
    live_cuda = live_w.as_subclass(FakeCudaTensor)

    freed_mod = SimpleNamespace(w13_weight=freed_cuda, w2_weight=freed_cuda)
    freed_scale_mod = SimpleNamespace(w13_weight=live_cuda, w2_weight=live_cuda)
    live_mod = SimpleNamespace(w13_weight=live_cuda, w2_weight=live_cuda)

    freed_experts = SimpleNamespace(
        moe_config=SimpleNamespace(
            activation=MoEActivation.SILU,
            intermediate_size_per_partition=512,
            experts_per_token=6,
            in_dtype=torch.bfloat16,
        ),
        activation_config=ApplyMoEActivationConfig(),
        quant_config=SimpleNamespace(w2_hadamard_block_size=None),
        humming_configs={"w2": SimpleNamespace()},
        num_experts=64,
        global_num_experts=64,
    )
    freed_scale_experts = SimpleNamespace(
        quant_config=SimpleNamespace(w1_scale=freed_cuda),
    )
    live_experts = SimpleNamespace(
        quant_config=SimpleNamespace(w1_scale=live_cuda, w2_scale=live_cuda),
    )

    assert hw._has_freed_weights(freed_mod)  # type: ignore[arg-type]
    assert not hw._has_live_humming_weights(freed_mod, freed_experts)  # type: ignore[arg-type]
    assert not hw._has_live_humming_weights(freed_scale_mod, freed_scale_experts)  # type: ignore[arg-type]
    assert hw._has_live_humming_weights(live_mod, live_experts)  # type: ignore[arg-type]

    monkeypatch.setattr(
        hw,
        "resolve_indexed_activation_quant",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("freed layer visited")),
    )
    assert hw._collect_indexed_activation_specs([(freed_mod, freed_experts)]) == []  # type: ignore[list-item]
    assert hw._warm_humming_indexed_buckets([(freed_mod, freed_experts)], 16384) == 0  # type: ignore[list-item]
