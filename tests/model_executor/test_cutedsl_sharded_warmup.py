# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for rank-sharded CuTeDSL warmup and DSv4/4.1 ll_bf16 warmup."""

from __future__ import annotations

import functools
import types
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from vllm.distributed import parallel_state
from vllm.model_executor.kernels.linear.cost_model import DeviceSpec
from vllm.model_executor.kernels.linear.cute_dsl import _ll_bf16_sm12x as sm12x
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
from vllm.model_executor.warmup import (
    cutedsl_warmup as cutedsl_warmup_mod,
)
from vllm.model_executor.warmup import (
    jit_warmup_cutedsl_helper,
    jit_warmup_triton_helper,
)
from vllm.model_executor.warmup.cutedsl_warmup import (
    CuTeDSLCompileUnit,
    _compile_cutedsl_warmup_units,
    cutedsl_warmup,
    register_cutedsl_warmup_provider,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry, VllmJitKernel
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import VllmCuTeDSLJitKernel
from vllm.model_executor.warmup.kernel_warmup import _warmup_ll_bf16_router_gemm
from vllm.model_executor.warmup.scheduler import (
    estimate_shape_compile_weight,
    lpt_partition_by_rank,
    schedule_warmup_items_for_rank,
)
from vllm.models.deepseek_v4 import compressor as dsv4_compressor
from vllm.models.deepseek_v41 import attention as dsv41_attention


def _set_world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    local_rank: int,
    world_size: int,
    node_count: int = 1,
    explicit_local_world_size: int | None = None,
) -> None:
    attrs: dict[str, Any] = {"local_rank": local_rank, "world_size": world_size}
    if explicit_local_world_size is not None:
        attrs["local_world_size"] = explicit_local_world_size
    monkeypatch.setattr(parallel_state, "_WORLD", types.SimpleNamespace(**attrs))
    monkeypatch.setattr(parallel_state, "_NODE_COUNT", node_count)


def _mock_family(monkeypatch: pytest.MonkeyPatch, family: int) -> None:
    from vllm import platforms

    monkeypatch.setattr(platforms.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        platforms.current_platform, "is_device_capability", lambda cap: False
    )
    monkeypatch.setattr(
        platforms.current_platform, "is_device_capability_family", lambda f: f == family
    )
    # RTX PRO 6000: the device limits of the SM12x cost model.
    device = DeviceSpec(188, 102400, 101376, 65536, 1536, 128 << 20, 1.792e12, 2.43e9)
    monkeypatch.setattr(sm12x, "device_spec", lambda index: device)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)


def _reset_ll_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ll_bf16, "_low_batch_shapes", set())
    monkeypatch.setattr(ll_bf16, "_low_batch_shape_dtypes", {})
    monkeypatch.setattr(ll_bf16, "_low_batch_supported", lambda: True)
    monkeypatch.setattr(ll_bf16, "is_available", lambda: True)


def _run_ranks(
    monkeypatch: pytest.MonkeyPatch,
    fn: Callable[[int], list[Any]],
    world_size: int = 8,
) -> list[list[Any]]:
    results = []
    for rank in range(world_size):
        _set_world(monkeypatch, local_rank=rank, world_size=world_size)
        results.append(fn(rank))
    return results


def _assert_sharded_partition(
    per_rank: list[list[Any]],
    expected: list[Any],
    *,
    weight_fn: Callable[[Any], float] | None = None,
) -> None:
    num_bins = min(len(per_rank), len(expected))
    bins = lpt_partition_by_rank(expected, num_bins, weight_fn=weight_fn)
    first_slices: list[Any] = []
    for rank, ordered in enumerate(per_rank):
        assert len(ordered) == len(expected)
        assert set(ordered) == set(expected)
        expected_first = bins[rank % num_bins]
        assert ordered[: len(expected_first)] == expected_first
        if rank < num_bins:
            first_slices.extend(expected_first)
    assert len(first_slices) == len(expected)
    assert set(first_slices) == set(expected)


def test_schedule_warmup_items_for_rank_sharding_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = list(range(25))
    per_rank = _run_ranks(monkeypatch, lambda _r: schedule_warmup_items_for_rank(items))
    _assert_sharded_partition(per_rank, items)
    assert per_rank[3][:6] == [3, 11, 19, 4, 12, 20]

    short = [0, 1, 2, 3]
    short_per_rank = _run_ranks(
        monkeypatch, lambda _r: schedule_warmup_items_for_rank(short)
    )
    _assert_sharded_partition(short_per_rank, short)
    assert [ordered[0] for ordered in short_per_rank] == [0, 1, 2, 3, 0, 1, 2, 3]

    _set_world(monkeypatch, local_rank=5, world_size=16, node_count=2)
    assert schedule_warmup_items_for_rank(items)[:3] == [5, 13, 21]
    _set_world(monkeypatch, local_rank=2, world_size=16, explicit_local_world_size=8)
    assert schedule_warmup_items_for_rank(items)[:3] == [2, 10, 18]

    monkeypatch.setattr(parallel_state, "_WORLD", None)
    monkeypatch.setattr(parallel_state, "_NODE_COUNT", None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    assert schedule_warmup_items_for_rank(items) == items
    assert schedule_warmup_items_for_rank([]) == []
    assert schedule_warmup_items_for_rank([7]) == [7]
    _set_world(monkeypatch, local_rank=0, world_size=1)
    assert schedule_warmup_items_for_rank(items) == items


def test_dsv4_compressor_and_dsv41_low_batch_linear_single_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        parallel_state, "_TP", types.SimpleNamespace(rank_in_group=0, world_size=1)
    )
    _reset_ll_bf16(monkeypatch)
    monkeypatch.setattr(
        dsv4_compressor, "is_b12x_bf16_prefill_supported", lambda: False
    )

    dsv4_compressor.DeepseekV4CompressorKVScoreLinear(
        5120, [512, 512], bias=False, disable_tp=True, params_dtype=torch.bfloat16
    )
    dsv41_attention._LowBatchReplicatedLinear(
        5120, 32, bias=False, quant_config=None, params_dtype=torch.bfloat16
    )
    dsv41_attention._LowBatchReplicatedLinear(
        512, 128, bias=False, quant_config=None, params_dtype=torch.bfloat16
    )

    by_dtype = ll_bf16.low_batch_warmup_shapes_by_dtype()
    assert by_dtype[torch.float32] == ((5120, 1024),)
    assert by_dtype[torch.bfloat16] == ((512, 128), (5120, 32))


def test_warmup_ll_bf16_skips_sm120_lm_head_c1_pdl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_family(monkeypatch, 120)
    _set_world(monkeypatch, local_rank=0, world_size=1)
    _reset_ll_bf16(monkeypatch)
    ll_bf16.register_low_batch_shape(5120, 16160, output_dtype=torch.bfloat16)
    ll_bf16.register_low_batch_shape(512, 128, output_dtype=torch.bfloat16)
    ll_bf16.register_low_batch_shape(5120, 256, output_dtype=torch.float32)

    c1_shapes_seen: dict[torch.dtype, tuple[tuple[int, int], ...]] = {}
    main_compiled: list[ll_bf16.LLBf16Gemm.CompileKey] = []
    c1_compiled: list[ll_bf16.LLBf16Gemm.CompileKey] = []
    orig_c1 = ll_bf16.ll_bf16_gemm_c1_pdl_kernel.get_warmup_keys

    def record_c1(*, shapes, m_values, output_dtype=torch.float32):
        c1_shapes_seen[output_dtype] = tuple(shapes)
        return orig_c1(shapes=shapes, m_values=m_values, output_dtype=output_dtype)

    monkeypatch.setattr(
        ll_bf16.ll_bf16_gemm_c1_pdl_kernel, "get_warmup_keys", record_c1
    )
    monkeypatch.setattr(ll_bf16.ll_bf16_gemm_kernel, "compile", main_compiled.append)
    monkeypatch.setattr(
        ll_bf16.ll_bf16_gemm_c1_pdl_kernel, "compile", c1_compiled.append
    )

    _warmup_ll_bf16_router_gemm(torch.nn.Module())
    assert c1_shapes_seen[torch.bfloat16] == ((512, 128),)
    assert c1_shapes_seen[torch.float32] == ((5120, 256),)
    lm_head_key = ll_bf16.LLBf16Gemm.CompileKey(
        backend="splitk", split_k=1, num_stages=2, output_dtype=torch.bfloat16
    )
    assert lm_head_key in main_compiled
    assert all(k.K != 5120 or k.output_dtype != torch.bfloat16 for k in c1_compiled)

    ll_bf16._low_batch_shapes.clear()
    ll_bf16._low_batch_shape_dtypes.clear()
    ll_bf16.register_low_batch_shape(5120, 16160, output_dtype=torch.bfloat16)
    c1_shapes_seen.clear()
    main_compiled.clear()
    c1_compiled.clear()

    _warmup_ll_bf16_router_gemm(torch.nn.Module())
    assert c1_shapes_seen == {} and c1_compiled == [] and len(main_compiled) > 0

    _mock_family(monkeypatch, 100)
    _warmup_ll_bf16_router_gemm(torch.nn.Module())
    assert c1_shapes_seen[torch.bfloat16] == ((5120, 16160),) and len(c1_compiled) == 1


def test_ll_bf16_warmup_and_router_gemm_are_rank_sharded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_family(monkeypatch, 120)
    _reset_ll_bf16(monkeypatch)
    kernel = ll_bf16.LLBf16Gemm()
    shapes = ((512, 128), (5120, 32), (5120, 16160))
    m_values = tuple(range(2, 17))
    expected = kernel.get_warmup_keys(
        shapes=shapes, m_values=m_values, output_dtype=torch.bfloat16
    )

    def run_direct(_rank: int) -> list[ll_bf16.LLBf16Gemm.CompileKey]:
        rec: list[ll_bf16.LLBf16Gemm.CompileKey] = []
        monkeypatch.setattr(kernel, "compile", rec.append)
        kernel.warmup(shapes=shapes, m_values=m_values, output_dtype=torch.bfloat16)
        return rec

    _assert_sharded_partition(
        _run_ranks(monkeypatch, run_direct),
        expected,
        weight_fn=estimate_shape_compile_weight,
    )

    for shape, dtype in (
        ((5120, 256), torch.float32),
        ((512, 128), torch.bfloat16),
        ((5120, 32), torch.bfloat16),
        ((5120, 16160), torch.bfloat16),
    ):
        ll_bf16.register_low_batch_shape(*shape, output_dtype=dtype)

    def run_router(_rank: int) -> list[tuple[str, ll_bf16.LLBf16Gemm.CompileKey]]:
        out: list[tuple[str, ll_bf16.LLBf16Gemm.CompileKey]] = []
        monkeypatch.setattr(
            ll_bf16.ll_bf16_gemm_kernel, "compile", lambda k: out.append(("main", k))
        )
        monkeypatch.setattr(
            ll_bf16.ll_bf16_gemm_c1_pdl_kernel,
            "compile",
            lambda k: out.append(("c1", k)),
        )
        _warmup_ll_bf16_router_gemm(torch.nn.Module())
        return out

    _set_world(monkeypatch, local_rank=0, world_size=1)
    baseline = run_router(0)
    _assert_sharded_partition(
        _run_ranks(monkeypatch, run_router),
        baseline,
        weight_fn=lambda item: estimate_shape_compile_weight(item[1]),
    )


def test_cutedsl_warmup_compiles_in_rank_sharded_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_family(monkeypatch, 120)
    monkeypatch.setattr(cutedsl_warmup_mod, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    expected = [f"k{i:02d}" for i in range(12)]

    def run_units(_rank: int) -> list[str]:
        compiled: list[str] = []
        units = [
            CuTeDSLCompileUnit("u", k, functools.partial(compiled.append, k))
            for k in expected
        ]
        assert _compile_cutedsl_warmup_units(units) == len(expected)
        return compiled

    _assert_sharded_partition(
        _run_ranks(monkeypatch, run_units),
        expected,
        weight_fn=estimate_shape_compile_weight,
    )

    providers: weakref.WeakSet[object] = weakref.WeakSet()
    monkeypatch.setattr(cutedsl_warmup_mod, "_CUTEDSL_WARMUP_PROVIDERS", providers)

    class _Provider:
        def __init__(self, name: str, keys: list[str], sink: list[str]) -> None:
            self._name, self._keys, self._sink = name, keys, sink

        def get_cutedsl_warmup_compile_units(self) -> tuple[CuTeDSLCompileUnit, ...]:
            return tuple(
                CuTeDSLCompileUnit(
                    self._name,
                    (self._name, k),
                    functools.partial(self._sink.append, f"{self._name}:{k}"),
                )
                for k in self._keys
            )

    def run_full(rank: int) -> list[str]:
        providers.clear()
        sink: list[str] = []
        p_a = _Provider("alpha", [f"a{i}" for i in range(5)], sink)
        p_b = _Provider("beta", [f"b{i}" for i in range(5)], sink)
        for p in (p_b, p_a) if rank % 2 else (p_a, p_b):
            register_cutedsl_warmup_provider(p)
        cutedsl_warmup()
        return sink

    canonical = [f"alpha:a{i}" for i in range(5)] + [f"beta:b{i}" for i in range(5)]
    _assert_sharded_partition(
        _run_ranks(monkeypatch, run_full),
        canonical,
        weight_fn=estimate_shape_compile_weight,
    )


def test_jit_warmup_registry_and_cutedsl_helper_shard_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vllm.distributed.is_global_first_rank", lambda: False)

    @dataclass(frozen=True, slots=True)
    class _Key:
        tag: str
        idx: int

    class _SerialKernel(VllmJitKernel[_Key]):
        def __init__(self, tag: str, count: int, log: list[_Key]) -> None:
            self._tag, self._count, self._log = tag, count, log
            super().__init__()

        def get_warmup_keys(self) -> list[_Key]:
            return [_Key(self._tag, i) for i in range(self._count)]

        def compile(self, compile_key: _Key) -> None:
            self._log.append(compile_key)

    expected_serial = [
        *(_Key("a", i) for i in range(3)),
        *(_Key("b", i) for i in range(2)),
        *(_Key("c", i) for i in range(4)),
    ]

    def run_registry(_rank: int) -> list[_Key]:
        log: list[_Key] = []
        registry = JitWarmupRegistry(types.SimpleNamespace())
        with registry.activate():
            _SerialKernel("a", 3, log).register_warmup()
            _SerialKernel("b", 2, log).register_warmup()
            _SerialKernel("c", 4, log).register_warmup()
        registry.warmup()
        return log

    _assert_sharded_partition(
        _run_ranks(monkeypatch, run_registry),
        expected_serial,
        weight_fn=estimate_shape_compile_weight,
    )

    class _DirectCuTeDSLKernel(VllmCuTeDSLJitKernel[int]):
        kernel = staticmethod(lambda key: key)

        def get_warmup_keys(self) -> list[int]:
            return list(range(10))

        def warmup_inputs(self, compile_key: int) -> tuple[Any, ...]:
            return ()

    def run_helper(_rank: int) -> list[int]:
        compiled: list[int] = []
        monkeypatch.setattr(
            jit_warmup_cutedsl_helper,
            "compile_cutedsl",
            lambda entry, *a: compiled.append(entry),
        )
        _DirectCuTeDSLKernel().warmup()
        return compiled

    _assert_sharded_partition(
        _run_ranks(monkeypatch, run_helper),
        list(range(10)),
        weight_fn=estimate_shape_compile_weight,
    )

    triton_pool_calls: list[int] = []

    def fake_pool(compile_all, num_keys: int) -> None:
        triton_pool_calls.append(num_keys)
        compile_all()

    monkeypatch.setattr(jit_warmup_triton_helper, "compile_triton_warmup", fake_pool)

    class _ParallelTritonKernel(jit_warmup_triton_helper.VllmTritonJitKernel[_Key]):
        supports_parallel_compile = True  # type: ignore[assignment]

        def __init__(self, log: list[_Key]) -> None:
            self._log = log
            super().__init__()

        def warmup_inputs(self, compile_key: _Key) -> dict[str, Any]:
            return {}

        def get_warmup_keys(self) -> list[_Key]:
            return [_Key("triton", i) for i in range(4)]

        def compile(self, compile_key: _Key) -> None:
            self._log.append(compile_key)

        def compile_many(self, compile_keys) -> None:
            for key in compile_keys:
                self.compile(key)

    _set_world(monkeypatch, local_rank=3, world_size=8)
    triton_log: list[_Key] = []
    registry = JitWarmupRegistry(types.SimpleNamespace())
    with registry.activate():
        _ParallelTritonKernel(triton_log).register_warmup()
    registry.warmup()
    assert triton_pool_calls == [4]
    assert triton_log == [_Key("triton", i) for i in range(4)]
