# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accessors for the `b12x` package shipped with flashinfer-python."""

import importlib
import importlib.util
import os
from collections.abc import Callable, Hashable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

import torch

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Logical elements and encoded bytes per block.
B12X_BLOCK_CODECS = {"iq2_xs": (256, 74), "iq2_xxs": (256, 66), "q8_0": (32, 34)}


@dataclass(frozen=True, slots=True)
class B12xWarmupUnit:
    name: str
    key: Hashable
    compile: Callable[[], None]


_HAS_B12X = importlib.util.find_spec("b12x") is not None


def _import_submodule(module_name: str) -> ModuleType | None:
    if not _HAS_B12X:
        return None
    try:
        return importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError):
        return None


_B12X_SUBMODULES = {
    module_name: _import_submodule(module_name)
    for module_name in (
        "b12x.attention.paged",
        "b12x.gemm",
        "b12x.gemm.bf16_gemv",
        "b12x.gemm.blockscaled",
        "b12x.gemm._shared.wo_mxfp8",
        # TODO: Remove once B12X exposes the scale-swizzle API publicly.
        "b12x._lib.intrinsics",
        # TODO: Remove once B12X exposes program retention publicly.
        "b12x._lib.compile_plan",
        "b12x.gemm.mxfp8_linear",
        "b12x.gemm.tensor_fp8_linear",
        "b12x.moe.fused_moe",
    )
}


def has_b12x() -> bool:
    """Return whether the b12x package is available."""
    return _HAS_B12X


def _get_submodule(module_name: str) -> ModuleType | None:
    return _B12X_SUBMODULES.get(module_name)


def get_b12x_gemm() -> ModuleType | None:
    return _get_submodule("b12x.gemm")


def get_b12x_bf16_gemv() -> ModuleType | None:
    return _get_submodule("b12x.gemm.bf16_gemv")


def get_b12x_wo_mxfp8() -> ModuleType | None:
    return _get_submodule("b12x.gemm._shared.wo_mxfp8")


def get_b12x_blockscaled() -> ModuleType | None:
    return _get_submodule("b12x.gemm.blockscaled")


def get_b12x_intrinsics() -> ModuleType | None:
    return _get_submodule("b12x._lib.intrinsics")


def get_b12x_mxfp8_linear() -> ModuleType | None:
    return _get_submodule("b12x.gemm.mxfp8_linear")


def get_b12x_tensor_fp8_linear() -> ModuleType | None:
    return _get_submodule("b12x.gemm.tensor_fp8_linear")


def get_b12x_fused_moe() -> ModuleType | None:
    return _get_submodule("b12x.moe.fused_moe")


def get_b12x_paged_attention() -> ModuleType | None:
    return _get_submodule("b12x.attention.paged")


# Retention scopes of B12X programs kept loaded for the process (CUDA graphs
# and non-prepared kernels warmed before subsequent `b12x.preparation` calls).
_CUDAGRAPH_PROGRAMS: list[object] = []


def _b12x_compile_plan() -> ModuleType | None:
    compile_plan = _get_submodule("b12x._lib.compile_plan")
    # FlashInfer ships B12X on every CUDA install and the retention scope hooks
    # Triton launches, so it is limited to SM12x, where B12X kernels run.
    if (
        compile_plan is None
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return None
    return compile_plan


def _remember_retained_scope(retained: object) -> None:
    if not any(existing is retained for existing in _CUDAGRAPH_PROGRAMS):
        _CUDAGRAPH_PROGRAMS.append(retained)


@contextmanager
def retain_b12x_programs() -> Iterator[None]:
    """Keep the B12X programs launched in this scope loaded for the process.

    B12X holds compiled programs weakly and evicts unretained Triton/CuTe
    programs whenever a later `b12x.preparation` runs. Callers must not hold
    this scope around `b12x.preparation` itself, or losing autotune candidates
    would be retained too.
    """
    compile_plan = _b12x_compile_plan()
    if compile_plan is None:
        yield
        return
    with compile_plan.retain_compiled_programs() as retained:
        yield
    _remember_retained_scope(retained)


@contextmanager
def retain_b12x_programs_for_cudagraphs() -> Iterator[None]:
    """Keep the B12X programs launched during CUDA graph capture loaded.

    B12X holds compiled programs weakly and their CUDA libraries are unloaded
    once a program is garbage collected, while captured CUDA graphs keep
    launching the kernels.
    """
    with retain_b12x_programs():
        yield


def retain_b12x_triton_kernels(fns: Iterable[Any], device: Any) -> int:
    """Retain settled `b12x.*` Triton specializations in `fn.device_caches`.

    Compile-only Triton specialization warmup settles `FutureKernel` entries
    into `fn.device_caches[device][0]` outside a live launch scope. Recording
    those `b12x.*` `CompiledKernel` objects prevents a later `b12x.preparation`
    from evicting them via `evict_unretained_triton`.
    """
    compile_plan = _b12x_compile_plan()
    if compile_plan is None:
        return 0
    if isinstance(device, torch.device):
        device = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
    kernels: list[tuple[tuple[Any, ...], Any]] = []
    for fn in fns:
        module = getattr(getattr(fn, "fn", fn), "__module__", "")
        if module != "b12x" and not module.startswith("b12x."):
            continue
        device_caches = getattr(fn, "device_caches", None)
        if not isinstance(device_caches, dict):
            continue
        entry = device_caches.get(device)
        if not entry or not isinstance(entry[0], dict):
            continue
        for kernel in entry[0].values():
            result_fn = getattr(kernel, "result", None)
            if callable(result_fn):
                kernel = result_fn(True)
                if kernel is None:
                    continue
            try:
                keys = compile_plan.program_keys(kernel)
            except TypeError:
                continue
            if keys:
                kernels.append((keys, kernel))
    if not kernels:
        return 0
    with compile_plan.retain_compiled_programs() as retained:
        for keys, kernel in kernels:
            for program in keys:
                compile_plan.record_program(program, kernel)
    _remember_retained_scope(retained)
    return len(kernels)


def b12x_warmup_token_counts(
    *,
    max_tokens: int,
    cudagraph_capture_sizes: Iterable[int] = (),
) -> tuple[int, ...]:
    # Serving runs the CUDA graph sizes exactly and eager steps (chunks,
    # microbatches, token shards) at any row count up to `max_tokens`. B12X
    # keeps one default plan per power-of-two row capacity, so one count per
    # capacity covers the eager rows; it deduplicates counts that share a plan.
    max_tokens = int(max_tokens)
    counts = {1 << bit for bit in range(max_tokens.bit_length())}
    counts.add(1)
    # FlashInfer b12x ZeroCopy MXFP8 GEMV v2 compiles exact tile_m buckets
    # (1, 2, 4, 6, 8, 12) and pre-allocates tiny split-K workspaces at compile
    # time; warm 6 and 12 when active so capture never hits an unallocated bucket.
    if os.environ.get("B12X_ZERO_COPY_DECODE_GEMV", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        for zc_bucket in (6, 12):
            if zc_bucket <= max_tokens:
                counts.add(zc_bucket)
    counts.update(int(size) for size in cudagraph_capture_sizes if int(size) > 0)
    if max_tokens > 0:
        counts.add(max_tokens)
    return tuple(sorted(counts))


def _dsv41_boundary_subgraph_plan_sizes(vllm_config: "VllmConfig") -> tuple[int, ...]:
    """Return boundary-skip encoder/decoder CUDA graph sizes for Decode so
    load-time `b12x` regime planning covers them even under FULL_DECODE_ONLY."""
    if getattr(vllm_config, "uses_dsv41_encoder_only_handoff", False) is not True:
        return ()
    if getattr(vllm_config, "is_dsv41_encoder_only_prefill", False) is True:
        return ()
    model_config = getattr(vllm_config, "model_config", None)
    if getattr(model_config, "enforce_eager", False):
        return ()
    scheduler = vllm_config.scheduler_config
    max_num_seqs = getattr(scheduler, "max_num_seqs", None)
    max_num_tokens = getattr(scheduler, "max_num_batched_tokens", None)
    if (
        not isinstance(max_num_seqs, int)
        or max_num_seqs <= 0
        or not isinstance(max_num_tokens, int)
        or max_num_tokens <= 0
    ):
        return ()
    from vllm.config.kv_transfer import resolve_dsv41_boundary_subgraph_plan

    plan = resolve_dsv41_boundary_subgraph_plan(vllm_config)
    return tuple(sorted({*plan.encoder_sizes, *plan.decoder_sizes}))


def b12x_plan_capacity(vllm_config: "VllmConfig") -> tuple[int, tuple[int, ...]]:
    """Return the largest row count the scheduler can send to a linear and the
    CUDA graph capture sizes below it. Planning these at load time keeps b12x
    from preparing an undeclared row count on first use after CUDA graph
    capture. On GB10 that crashed NVFP4 W4A16 Nemotron-3.5-Bolt; it does not
    reproduce with b12x alone yet, so there is no upstream issue to link."""
    scheduler = vllm_config.scheduler_config
    capture_sizes = list(vllm_config.compilation_config.cudagraph_capture_sizes or ())
    replay_sizes = getattr(
        vllm_config.compilation_config,
        "decoder_replay_cudagraph_capture_sizes",
        None,
    )
    if replay_sizes:
        capture_sizes.extend(replay_sizes)
    capture_sizes.extend(_dsv41_boundary_subgraph_plan_sizes(vllm_config))
    capacity = max(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_scheduled_tokens or 0,
        *capture_sizes,
    )
    return capacity, tuple(sorted({m for m in capture_sizes if 0 < m < capacity}))


def plan_b12x_blockscaled(
    api: ModuleType,
    vllm_config: "VllmConfig",
    query_fields: dict[str, Any],
    **plan_kwargs: Any,
) -> tuple[Any, Any]:
    """Plan a b12x blockscaled linear for every row count it can be called with.

    `query_fields` are the `BlockscaledQuery` fields other than `num_tokens`;
    `plan_kwargs` are passed to `plan_regimes`. Returns the query and its plan.
    """
    capacity, exact_m = b12x_plan_capacity(vllm_config)
    query = api.BlockscaledQuery(num_tokens=capacity, **query_fields)
    return query, api.plan_regimes(query, exact_m=exact_m, **plan_kwargs)


def _same_packed_layout(current: Any, replacement: Any) -> bool:
    if type(current) is not type(replacement):
        return False
    if isinstance(current, torch.Tensor):
        return (
            current.shape == replacement.shape
            and current.stride() == replacement.stride()
            and current.dtype == replacement.dtype
            and current.device == replacement.device
        )
    if is_dataclass(current):
        return all(
            _same_packed_layout(
                getattr(current, field.name),
                getattr(replacement, field.name),
            )
            for field in fields(current)
        )
    return bool(current == replacement)


def _copy_packed_tensors(current: Any, replacement: Any) -> None:
    if isinstance(current, torch.Tensor):
        current.copy_(replacement)
    elif is_dataclass(current):
        for field in fields(current):
            _copy_packed_tensors(
                getattr(current, field.name),
                getattr(replacement, field.name),
            )


@torch.no_grad()
def reuse_packed_weight_storage(current: Any, replacement: Any) -> Any:
    """Reuse packed tensor addresses when a compatible weight is reloaded."""
    if current is None or not _same_packed_layout(current, replacement):
        return replacement
    _copy_packed_tensors(current, replacement)
    return current
