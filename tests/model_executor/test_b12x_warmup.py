# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from vllm.model_executor.kernels.linear import (
    B12xFp8BlockScaledMMKernel,
    B12xMxFp4LinearKernel,
    B12xMxfp8LinearKernel,
    B12xNvFp4LinearKernel,
    B12xTensorFP8ScaledMMLinearKernel,
)
from vllm.model_executor.warmup.b12x_warmup import b12x_warmup
from vllm.utils.b12x import (
    B12xWarmupUnit,
    b12x_plan_capacity,
    b12x_warmup_token_counts,
)


@pytest.mark.parametrize(
    ("batched", "scheduled", "capture_sizes", "expected"),
    [
        (2048, None, [1, 2, 8, 128], (2048, (1, 2, 8, 128))),
        (2048, 4096, [1, 2, 8], (4096, (1, 2, 8))),
        (64, None, [0, 1, 64, 128], (128, (1, 64))),
        (256, None, None, (256, ())),
    ],
)
def test_b12x_plan_capacity_covers_scheduler_and_capture_sizes(
    batched, scheduled, capture_sizes, expected
) -> None:
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=batched, max_num_scheduled_tokens=scheduled
        ),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=capture_sizes),
    )
    assert b12x_plan_capacity(config) == expected


def test_b12x_plan_capacity_includes_decoder_replay_capture_sizes() -> None:
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=2048, max_num_scheduled_tokens=None
        ),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 8, 64],
            decoder_replay_cudagraph_capture_sizes=[128, 384],
        ),
    )
    assert b12x_plan_capacity(config) == (2048, (1, 8, 64, 128, 384))


def test_b12x_warmup_token_counts_cover_serving_regimes() -> None:
    # Graph sizes exactly, eager rows by power-of-two plan capacity.
    assert b12x_warmup_token_counts(
        max_tokens=3000,
        cudagraph_capture_sizes=[1, 2, 24, 128],
    ) == (1, 2, 4, 8, 16, 24, 32, 64, 128, 256, 512, 1024, 2048, 3000)


@pytest.mark.parametrize("is_embedding", [False, True])
def test_b12x_block_quant_warmup_covers_each_layers_plans(monkeypatch, is_embedding):
    from vllm.model_executor.layers.quantization.modelopt_block_quant import (
        ModelOptBlockQuantLinearMethod,
    )
    from vllm.model_executor.warmup.b12x_warmup import _collect_warmup_units

    method = object.__new__(ModelOptBlockQuantLinearMethod)
    method.codec = "q8_0"
    method.is_embedding = is_embedding
    model = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    calls = []
    monkeypatch.setattr(
        method, "apply", lambda layer, x: calls.append((layer, x.shape, x.dtype))
    )
    monkeypatch.setattr(
        method,
        "embedding",
        lambda layer, ids: calls.append((layer, ids.shape, ids.dtype)),
    )
    for index, layer in enumerate(model):
        layer.b12x_warmup_provider = method
        if is_embedding:
            layer.weight = torch.nn.Parameter(
                torch.empty((8, 8, 34), dtype=torch.uint8), requires_grad=False
            )
            layer.b12x_embedding_plans = {
                dtype: SimpleNamespace(
                    handle=2 * index + offset, query=SimpleNamespace(max_rows=32)
                )
                for offset, dtype in enumerate((torch.int32, torch.int64))
            }
        else:
            layer.b12x_block_weight = SimpleNamespace(
                in_features=256, values=torch.empty(1)
            )
            layer.b12x_block_plan = SimpleNamespace(
                handle=index, token_counts=(1, 4, 32)
            )

    units = list(_collect_warmup_units(model, (1, 17, 32), torch.bfloat16))
    assert len(units) == 2
    for unit in units:
        unit.compile()
    expected = (
        [((32,), torch.int32), ((32,), torch.int64)]
        if is_embedding
        else [((rows, 256), torch.bfloat16) for rows in (1, 4, 17, 32)]
    )
    assert calls == [
        (layer, shape, dtype) for layer in model for shape, dtype in expected
    ]


@pytest.mark.parametrize(
    ("kernel_cls", "module_name", "call_name", "layer", "name"),
    [
        (
            B12xMxFp4LinearKernel,
            "vllm.model_executor.kernels.linear.mxfp4.b12x",
            "_apply_b12x_mxfp4_linear",
            SimpleNamespace(
                weight=torch.empty((48, 64), dtype=torch.uint8),
                weight_scale=torch.empty((128, 4), dtype=torch.uint8),
            ),
            "MXFP4",
        ),
        (
            B12xNvFp4LinearKernel,
            "vllm.model_executor.kernels.linear.nvfp4.b12x",
            "_apply_b12x_nvfp4_linear",
            SimpleNamespace(
                weight=torch.empty((48, 64), dtype=torch.uint8),
                weight_scale=torch.empty((128, 8), dtype=torch.float8_e4m3fn),
                input_global_scale_inv=torch.tensor(2.0),
                alpha=torch.tensor(0.25),
            ),
            "NVFP4",
        ),
        (
            B12xFp8BlockScaledMMKernel,
            "vllm.model_executor.kernels.linear.scaled_mm.b12x",
            "_run_b12x_fp8_block_scaled_mm",
            SimpleNamespace(
                weight=torch.empty((256, 128), dtype=torch.float8_e4m3fn),
                weight_scale_inv=torch.empty((2, 1), dtype=torch.float32),
            ),
            "block-FP8",
        ),
    ],
)
def test_b12x_warmup_units_cover_token_counts(
    monkeypatch,
    kernel_cls,
    module_name: str,
    call_name: str,
    layer,
    name: str,
) -> None:
    calls = []
    monkeypatch.setattr(
        importlib.import_module(module_name),
        call_name,
        lambda *args: calls.append(args),
    )
    kernel = object.__new__(kernel_cls)

    unit = kernel.get_b12x_warmup_unit(layer, (1, 8), torch.bfloat16)
    unit.compile()

    assert unit.name == name
    assert [args[0].shape[0] for args in calls] == [1, 8]
    assert unit.key[-1] == torch.bfloat16


def test_b12x_mxfp8_warmup_unit(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    calls = []
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: SimpleNamespace(
            mm=lambda *args, **kwargs: calls.append((args, kwargs))
        ),
    )
    monkeypatch.setattr(
        b12x_mod,
        "current_stream",
        lambda: SimpleNamespace(cuda_stream=object()),
    )
    packed_weight = SimpleNamespace(
        in_features=128,
        padded_in_features=128,
        out_features=256,
        weight=SimpleNamespace(values=torch.empty(1)),
    )
    layer = SimpleNamespace(b12x_mxfp8_packed_weight=packed_weight)
    kernel = object.__new__(B12xMxfp8LinearKernel)

    unit = kernel.get_b12x_warmup_unit(layer, (1, 8), torch.float16)
    unit.compile()

    assert [args[0].shape for args, _ in calls] == [(1, 128), (8, 128)]
    assert [kwargs["expected_m"] for _, kwargs in calls] == [1, 8]


def test_b12x_mxfp8_warmup_unit_with_prequantized_rows(monkeypatch) -> None:
    """A layer a producer hands MXFP8 rows also warms their GEMM."""
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    calls = []
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: SimpleNamespace(
            mm=lambda *args, **kwargs: calls.append((args, kwargs))
        ),
    )
    monkeypatch.setattr(
        b12x_mod,
        "current_stream",
        lambda: SimpleNamespace(cuda_stream=object()),
    )
    packed_weight = SimpleNamespace(
        in_features=128,
        padded_in_features=128,
        out_features=256,
        weight=SimpleNamespace(values=torch.empty(1)),
    )
    layer = SimpleNamespace(
        b12x_mxfp8_packed_weight=packed_weight, prequantized_input=True
    )
    kernel = object.__new__(B12xMxfp8LinearKernel)

    unit = kernel.get_b12x_warmup_unit(layer, (8,), torch.bfloat16)
    unit.compile()

    (
        (plain, _),
        (compact_rows, compact_kwargs),
        (flat_swizzled_rows, flat_swizzled_kwargs),
        (swizzled_rows, swizzled_kwargs),
    ) = calls
    codes, scales = compact_rows[0]
    flat_codes, flat_scales = flat_swizzled_rows[0]
    swizzled_codes, swizzled_scales = swizzled_rows[0]
    assert plain[0].dtype == torch.bfloat16
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == (8, 128)
    assert scales.dtype == torch.uint8 and scales.shape == (8, 4)
    assert flat_codes.dtype == torch.float8_e4m3fn and flat_codes.shape == (8, 128)
    assert flat_scales.dtype == torch.uint8 and flat_scales.shape == (512,)
    assert swizzled_codes.dtype == torch.float8_e4m3fn and swizzled_codes.shape == (
        8,
        128,
    )
    assert swizzled_scales.dtype == torch.uint8 and swizzled_scales.shape == (
        1,
        1,
        32,
        4,
        4,
    )
    assert compact_kwargs["out_dtype"] == torch.bfloat16
    assert compact_kwargs["expected_m"] == 8
    assert flat_swizzled_kwargs["out_dtype"] == torch.bfloat16
    assert flat_swizzled_kwargs["expected_m"] == 8
    assert swizzled_kwargs["out_dtype"] == torch.bfloat16
    assert swizzled_kwargs["expected_m"] == 8
    assert cast(tuple, unit.key)[-2] is True
    assert cast(tuple, unit.key)[-1] is False


def test_b12x_tensor_fp8_warmup_unit(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.scaled_mm.b12x as b12x_mod

    calls = []
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_tensor_fp8",
        lambda: SimpleNamespace(
            prewarm=lambda *args, **kwargs: calls.append((args, kwargs))
        ),
    )
    monkeypatch.setattr(
        b12x_mod,
        "current_stream",
        lambda: SimpleNamespace(cuda_stream=object()),
    )
    packed_weight = SimpleNamespace(
        in_features=128,
        padded_in_features=128,
        out_features=256,
        values=torch.empty(1),
    )
    layer = SimpleNamespace(b12x_tensor_fp8_packed_weight=packed_weight)
    kernel = object.__new__(B12xTensorFP8ScaledMMLinearKernel)

    unit = kernel.get_b12x_warmup_unit(layer, (1, 8), torch.bfloat16)
    unit.compile()

    assert calls[0][0] == (packed_weight, (1, 8))
    assert calls[0][1]["out_dtype"] == torch.bfloat16


def test_b12x_warmup_deduplicates_registered_signatures(monkeypatch) -> None:
    import vllm.model_executor.warmup.b12x_warmup as warmup_mod

    calls: list[tuple[str, tuple[int, ...], torch.dtype]] = []

    class Provider:
        def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
            return B12xWarmupUnit(
                name="fake",
                key=(type(self), layer.shape, output_dtype),
                compile=lambda: calls.append((layer.name, token_counts, output_dtype)),
            )

    provider = Provider()
    layers = [
        SimpleNamespace(name="first", shape=(128, 256), b12x_warmup_provider=provider),
        SimpleNamespace(
            name="duplicate", shape=(128, 256), b12x_warmup_provider=provider
        ),
        SimpleNamespace(name="second", shape=(256, 256), b12x_warmup_provider=provider),
        SimpleNamespace(),
    ]
    scans = 0

    def modules():
        nonlocal scans
        scans += 1
        return iter(layers)

    # The drafter's layers sit outside the target model's module tree.
    drafter_layers = [
        SimpleNamespace(name="draft", shape=(512, 256), b12x_warmup_provider=provider),
        SimpleNamespace(name="shared", shape=(128, 256), b12x_warmup_provider=provider),
    ]
    worker = SimpleNamespace(
        get_model=lambda: SimpleNamespace(modules=modules),
        get_draft_model=lambda: SimpleNamespace(modules=lambda: iter(drafter_layers)),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8,
            max_num_scheduled_tokens=32,
        ),
        model_config=SimpleNamespace(dtype=torch.float32),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(compile_sizes=[4, 16])
        ),
    )
    platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda family: family == 120,
    )
    synchronized = []
    monkeypatch.setattr(warmup_mod, "current_platform", platform)
    monkeypatch.setattr(
        warmup_mod.torch.accelerator,
        "synchronize",
        lambda: synchronized.append(True),
    )

    b12x_warmup(worker, [1, 2])

    assert scans == 1
    assert calls == [
        ("first", (1, 2, 4, 8, 16, 32), torch.bfloat16),
        ("second", (1, 2, 4, 8, 16, 32), torch.bfloat16),
        ("draft", (1, 2, 4, 8, 16, 32), torch.bfloat16),
    ]
    assert synchronized == [True]

    # Inner CUDA graph capture sizes (e.g. DecoderReplayCudaGraphManager) are
    # merged into b12x warmup token counts when present on model_state.
    calls.clear()
    worker.model_runner = SimpleNamespace(
        model_state=SimpleNamespace(inner_cudagraph_capture_sizes=lambda: (24, 384))
    )
    b12x_warmup(worker, [1, 2])
    expected_counts = (1, 2, 4, 8, 16, 24, 32, 384)
    assert calls == [
        ("first", expected_counts, torch.bfloat16),
        ("second", expected_counts, torch.bfloat16),
        ("draft", expected_counts, torch.bfloat16),
    ]


def test_b12x_plan_capacity_includes_replay_and_boundary_subgraph_sizes() -> None:
    d_config = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=True,
        is_dsv41_encoder_only_prefill=False,
        num_scheduled_spec_tokens=3,
        model_config=SimpleNamespace(
            enforce_eager=False,
            hf_text_config=SimpleNamespace(sliding_window=128),
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=32,
            max_num_batched_tokens=1024,
            max_num_scheduled_tokens=None,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32],
            decoder_replay_cudagraph_capture_sizes=[64, 192],
        ),
        kv_transfer_config=SimpleNamespace(
            get_dsv41_boundary_decoder_cudagraph_sizes=lambda: (160, 288, 512)
        ),
    )
    capacity, exact_m = b12x_plan_capacity(cast(Any, d_config))
    assert capacity == 1024
    for expected in (1, 2, 4, 8, 16, 32, 64, 128, 160, 192, 288, 512):
        assert expected in exact_m

    # Replay target_total_tokens=768 expands boundary decoder sizes past 736
    # (`96*5 + 2*128`) so b12x load-time regime planning covers 768 as well.
    from vllm.config.kv_transfer import Dsv41ReplayBudget

    d_768_config = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=True,
        is_dsv41_encoder_only_prefill=False,
        num_scheduled_spec_tokens=4,
        model_config=SimpleNamespace(
            enforce_eager=False,
            hf_text_config=SimpleNamespace(sliding_window=128),
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=96,
            max_num_batched_tokens=1024,
            max_num_scheduled_tokens=None,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32],
            decoder_replay_cudagraph_capture_sizes=None,
        ),
        kv_transfer_config=SimpleNamespace(
            get_dsv41_replay_budget=lambda: Dsv41ReplayBudget(
                target_total_tokens=768,
                min_tokens_per_step=128,
            ),
            get_dsv41_boundary_decoder_cudagraph_sizes=lambda: None,
        ),
    )
    cap_768, exact_m_768 = b12x_plan_capacity(cast(Any, d_768_config))
    assert cap_768 == 1024
    assert 768 in exact_m_768

    # Producer does not capture boundary-skip subgraphs.
    p_config = SimpleNamespace(
        uses_dsv41_encoder_only_handoff=True,
        is_dsv41_encoder_only_prefill=True,
        num_scheduled_spec_tokens=0,
        model_config=SimpleNamespace(
            enforce_eager=False,
            hf_text_config=SimpleNamespace(sliding_window=128),
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=16,
            max_num_batched_tokens=6144,
            max_num_scheduled_tokens=None,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 4],
            decoder_replay_cudagraph_capture_sizes=None,
        ),
        kv_transfer_config=None,
    )
    assert b12x_plan_capacity(cast(Any, p_config)) == (6144, (1, 2, 4))


def test_b12x_warmup_merges_inner_cudagraph_capture_sizes(monkeypatch) -> None:
    import vllm.model_executor.warmup.b12x_warmup as warmup_mod

    seen_counts: list[tuple[int, ...]] = []

    class Provider:
        def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
            return B12xWarmupUnit(
                name="fake",
                key=(type(self), layer.shape, output_dtype),
                compile=lambda: seen_counts.append(token_counts),
            )

    layer = SimpleNamespace(shape=(64, 64), b12x_warmup_provider=Provider())
    worker = SimpleNamespace(
        get_model=lambda: SimpleNamespace(modules=lambda: iter([layer])),
        get_draft_model=lambda: None,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=512,
            max_num_scheduled_tokens=None,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        model_runner=SimpleNamespace(
            model_state=SimpleNamespace(
                inner_cudagraph_capture_sizes=lambda: (160, 288, 352)
            )
        ),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(compile_sizes=None)
        ),
    )
    monkeypatch.setattr(
        warmup_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda family: family == 120,
        ),
    )
    monkeypatch.setattr(warmup_mod.torch.accelerator, "synchronize", lambda: None)

    b12x_warmup(cast(Any, worker), [1, 2, 4])

    assert len(seen_counts) == 1
    for expected in (1, 2, 4, 160, 288, 320, 352, 384, 512):
        assert expected in seen_counts[0]


def test_b12x_warmup_merges_prefill_capture_sizes_and_bounds_sizes(
    monkeypatch,
) -> None:
    import vllm.model_executor.warmup.b12x_warmup as warmup_mod

    seen_counts: list[tuple[int, ...]] = []

    class Provider:
        def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
            seen_counts.append(token_counts)
            return B12xWarmupUnit(
                name="fake",
                key=(type(self), layer.name, output_dtype),
                compile=lambda: None,
            )

    layer = SimpleNamespace(name="wo_b", b12x_warmup_provider=Provider())
    model = SimpleNamespace(modules=lambda: iter([layer]))
    monkeypatch.setattr(
        warmup_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda family: family == 120,
        ),
    )
    monkeypatch.setattr(warmup_mod.torch.accelerator, "synchronize", lambda: None)

    worker_large = SimpleNamespace(
        get_model=lambda: model,
        get_draft_model=lambda: None,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=2048,
            max_num_scheduled_tokens=None,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        model_runner=SimpleNamespace(model_state=None),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                compile_sizes=None,
                prefill_cudagraph_capture_token_sizes=[768, 2048],
            )
        ),
    )
    b12x_warmup(cast(Any, worker_large), [1, 8])
    assert len(seen_counts) == 1
    for expected in (1, 8, 320, 384, 768, 2048):
        assert expected in seen_counts[0]

    seen_counts.clear()
    worker_small = SimpleNamespace(
        get_model=lambda: model,
        get_draft_model=lambda: None,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=350,
            max_num_scheduled_tokens=None,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        model_runner=SimpleNamespace(model_state=None),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                compile_sizes=None,
                prefill_cudagraph_capture_token_sizes=[128],
            )
        ),
    )
    b12x_warmup(cast(Any, worker_small), [1, 8])
    assert len(seen_counts) == 1
    assert 320 in seen_counts[0]
    assert 384 not in seen_counts[0]
    assert 128 in seen_counts[0]


def test_b12x_warmup_includes_decode_request_spec_ladder_sizes(monkeypatch) -> None:
    import vllm.model_executor.warmup.b12x_warmup as warmup_mod
    from vllm.model_executor.warmup.b12x_warmup import b12x_warmup

    seen_counts: list[tuple[int, ...]] = []

    class Provider:
        def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
            seen_counts.append(token_counts)
            return B12xWarmupUnit(
                name="engram_wkv",
                key=(type(self), layer.name, output_dtype),
                compile=lambda: None,
            )

    layer = SimpleNamespace(name="engram_wkv", b12x_warmup_provider=Provider())
    model = SimpleNamespace(modules=lambda: iter([layer]))
    monkeypatch.setattr(
        warmup_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda family: family == 120,
        ),
    )
    monkeypatch.setattr(warmup_mod.torch.accelerator, "synchronize", lambda: None)

    worker_spec = SimpleNamespace(
        get_model=lambda: model,
        get_draft_model=lambda: None,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=512,
            max_num_scheduled_tokens=None,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        model_runner=SimpleNamespace(model_state=None),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                compile_sizes=None,
                prefill_cudagraph_capture_token_sizes=[128, 256],
                decode_cudagraph_capture_request_sizes=[28, 42, 160],
            ),
            speculative_config=SimpleNamespace(num_speculative_tokens=5),
        ),
    )
    b12x_warmup(cast(Any, worker_spec), [1, 8])
    assert len(seen_counts) == 1
    counts = seen_counts[0]
    # 28 * (1..6) = [28, 56, 84, 112, 140, 168]; 42 * (1..6) = [42, 84, 126, 168, 210, 252]
    for expected in (28, 42, 56, 84, 112, 126, 140, 160, 168, 210, 252, 320, 480):
        assert expected in counts
    # 160 * 4 = 640 > max_tokens (512) must be excluded.
    assert 640 not in counts

    # Without speculative_config, decode request sizes themselves (k=0) still warm.
    seen_counts.clear()
    worker_no_spec = SimpleNamespace(
        get_model=lambda: model,
        get_draft_model=lambda: None,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=200,
            max_num_scheduled_tokens=None,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        model_runner=SimpleNamespace(model_state=None),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                compile_sizes=None,
                prefill_cudagraph_capture_token_sizes=None,
                decode_cudagraph_capture_request_sizes=[42, 256],
            ),
            speculative_config=None,
        ),
    )
    b12x_warmup(cast(Any, worker_no_spec), [1, 8])
    assert len(seen_counts) == 1
    assert 42 in seen_counts[0]
    assert 256 not in seen_counts[0]


def test_retain_b12x_programs_and_triton_kernels(monkeypatch) -> None:
    import contextlib

    import vllm.utils.b12x as b12x_utils

    recorded: list[tuple[str, object]] = []
    scopes: list[object] = []

    @contextlib.contextmanager
    def _fake_retain_compiled_programs():
        scope = SimpleNamespace(owners={})
        scopes.append(scope)
        yield scope

    def _fake_program_keys(value):
        if isinstance(value, SimpleNamespace) and hasattr(value, "program_key"):
            return (value.program_key,)
        raise TypeError("unsupported")

    def _fake_record_program(program, owner=None):
        recorded.append((program, owner))

    fake_compile_plan = SimpleNamespace(
        retain_compiled_programs=_fake_retain_compiled_programs,
        program_keys=_fake_program_keys,
        record_program=_fake_record_program,
    )
    saved_scopes: list[object] = []
    monkeypatch.setattr(b12x_utils, "_CUDAGRAPH_PROGRAMS", saved_scopes)
    monkeypatch.setattr(
        b12x_utils,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda family: family == 120,
        ),
    )
    monkeypatch.setattr(
        b12x_utils,
        "_get_submodule",
        lambda name: fake_compile_plan if name == "b12x._lib.compile_plan" else None,
    )

    with b12x_utils.retain_b12x_programs():
        pass
    assert len(saved_scopes) == 1 and saved_scopes[0] is scopes[0]

    # Retain only b12x.* Triton kernels, resolving FutureKernel-like entries.
    k_compiled = SimpleNamespace(program_key="triton:a")
    k_resolved = SimpleNamespace(program_key="triton:b")
    k_future = SimpleNamespace(result=lambda wait=True: k_resolved)
    k_invalid = object()
    b12x_fn = SimpleNamespace(
        fn=SimpleNamespace(__module__="b12x.gemm._shared.wo_mxfp8"),
        device_caches={
            0: ({"a": k_compiled, "b": k_future, "c": k_invalid}, {}),
        },
    )
    vllm_fn = SimpleNamespace(
        fn=SimpleNamespace(__module__="vllm.model_executor.ops"),
        device_caches={0: ({"x": SimpleNamespace(program_key="triton:x")}, {})},
    )

    count = b12x_utils.retain_b12x_triton_kernels(
        [b12x_fn, vllm_fn], torch.device("cuda:0")
    )
    assert count == 2
    assert recorded == [("triton:a", k_compiled), ("triton:b", k_resolved)]
    assert len(saved_scopes) == 2 and saved_scopes[1] is scopes[1]
