# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch-breakpoint equivalence classes for FULL CUDA graph warmup.

Each positive integer breakpoint `b` defines a binary partition
`{[1..b], (b..inf)}` where kernel dispatch switches between `num_tokens <= b`
and `num_tokens > b`. The Common Refinement of all active module, layer, and
config breakpoints is their sorted union `B = (b_1, ..., b_k)`, inducing
intervals `[1..b_1]`, `(b_1..b_2]`, ..., `(b_k..inf)`.
"""

from bisect import bisect_left
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, runtime_checkable

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

DEFAULT_SMALL_M_THRESHOLD: int = 16
DEFAULT_DISPATCH_BREAKPOINTS: tuple[int, ...] = (32, 64, 128, 256)
TRITON_MAX_ALIGNMENT: int = 16

_DELEGATE_ATTRS = (
    "quant_method",
    "impl",
    "dcp_manager",
    "moe_kernel",
    "fused_experts",
)
_COMM_DELEGATE_ATTRS = ("fi_pcie_ipc_ar_comm", "fi_pcie_ipc_ag_comm")
_MIN_TOKEN_ATTRS = ("token_parallel_min_tokens",)
_MAX_TOKEN_ATTRS = ("direct_query_gather_max_tokens", "max_tokens_per_rank")


@runtime_checkable
class DispatchBreakpointProvider(Protocol):
    """Protocol for modules, quant methods, or attention backends declaring
    inclusive upper-bound token-count cutoffs (`<= b` vs `> b`)."""

    def cudagraph_warmup_breakpoints(self) -> Iterable[int]: ...


@runtime_checkable
class CudagraphPreCapturePlanner(Protocol):
    """Protocol for modules or attention backends with per-shape plans or
    metadata caches that must be initialized outside CUDA graph capture even
    when full-model eager warmup is skipped by equivalence-class dedup."""

    def cudagraph_pre_capture_key(self) -> Hashable: ...

    def prepare_for_cudagraph_capture(
        self,
        num_tokens: int,
        attn_metadata: Mapping[str, Any] | None,
    ) -> None: ...


def _is_positive_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def normalize_breakpoints(breakpoints: Iterable[int]) -> tuple[int, ...]:
    """Return sorted, deduplicated positive integer breakpoints."""
    return tuple(sorted({b for b in breakpoints if _is_positive_int(b)}))


def interval_index(num_tokens: int, breakpoints: Sequence[int]) -> int:
    """Return the Common Refinement interval index for `num_tokens`."""
    return bisect_left(breakpoints, num_tokens)


def resolve_model_from_capture_args(*sources: Any) -> nn.Module | None:
    """Resolve an `nn.Module` from direct modules, `.model`, or bound callbacks."""
    for source in sources:
        for candidate in (
            source,
            getattr(source, "model", None),
            getattr(getattr(source, "__self__", None), "model", None),
        ):
            if isinstance(candidate, nn.Module):
                return candidate
    return None


def _extract_object_breakpoints(obj: Any, breakpoints: set[int]) -> None:
    if isinstance(obj, DispatchBreakpointProvider):
        for value in obj.cudagraph_warmup_breakpoints():
            if _is_positive_int(value):
                breakpoints.add(value)
    for attr in _MIN_TOKEN_ATTRS:
        min_tokens = getattr(obj, attr, None)
        if _is_positive_int(min_tokens) and min_tokens > 1:
            breakpoints.add(min_tokens - 1)
    for attr in _MAX_TOKEN_ATTRS:
        max_tokens = getattr(obj, attr, None)
        if _is_positive_int(max_tokens):
            breakpoints.add(max_tokens)


def _iter_candidate_objects(
    model: nn.Module | DispatchBreakpointProvider | None,
    vllm_config: "VllmConfig | None",
    *,
    include_static_context: bool = True,
) -> Iterator[Any]:
    seen: set[int] = set()

    def visit(obj: Any) -> Iterator[Any]:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        yield obj
        for attr in _DELEGATE_ATTRS:
            delegate = getattr(obj, attr, None)
            if delegate is not None and id(delegate) not in seen:
                yield from visit(delegate)

    if isinstance(model, nn.Module):
        for module in model.modules():
            yield from visit(module)
    elif model is not None:
        yield from visit(model)

    if include_static_context:
        compilation_config = getattr(vllm_config, "compilation_config", None)
        static_ctx = getattr(compilation_config, "static_forward_context", None)
        if isinstance(static_ctx, Mapping):
            for layer in static_ctx.values():
                yield from visit(layer)

    try:
        from vllm.distributed import parallel_state
        from vllm.distributed.parallel_state import (
            get_tp_group,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            groups = [get_tp_group()]
            dp_group = parallel_state._DP
            if dp_group is not None and dp_group.world_size > 1:
                groups.append(dp_group)
            for group in groups:
                comm = getattr(group, "device_communicator", None)
                if comm is not None:
                    yield from visit(comm)
                    for attr in _COMM_DELEGATE_ATTRS:
                        sub = getattr(comm, attr, None)
                        if sub is not None:
                            yield from visit(sub)
    except Exception:
        pass


def _extract_fi_allreduce_breakpoint(
    pass_config: Any, vllm_config: "VllmConfig", tp_size: int, breakpoints: set[int]
) -> None:
    max_bytes: int | None = None
    max_size_mb = getattr(pass_config, "fi_allreduce_fusion_max_size_mb", None)
    if isinstance(max_size_mb, (int, float)) and not isinstance(max_size_mb, bool):
        max_bytes = int(max_size_mb * (1024 * 1024))
    elif callable(fn := getattr(pass_config, "flashinfer_max_size", None)):
        try:
            candidate = fn(tp_size)
        except RuntimeError:
            candidate = None
        if _is_positive_int(candidate):
            max_bytes = candidate
    if not max_bytes or max_bytes <= 0:
        return

    model_config = getattr(vllm_config, "model_config", None)
    dtype = getattr(model_config, "dtype", None)
    get_hidden_size = getattr(model_config, "get_hidden_size", None)
    if isinstance(dtype, torch.dtype) and callable(get_hidden_size):
        hidden_size = get_hidden_size()
        if _is_positive_int(hidden_size):
            row_bytes = hidden_size * dtype.itemsize
            if row_bytes > 0 and max_bytes >= row_bytes:
                breakpoints.add(max_bytes // row_bytes)


def _extract_config_breakpoints(
    vllm_config: "VllmConfig", breakpoints: set[int]
) -> None:
    scheduler = getattr(vllm_config, "scheduler_config", None)
    if _is_positive_int(max_seqs := getattr(scheduler, "max_num_seqs", None)):
        breakpoints.add(max_seqs)

    compilation = getattr(vllm_config, "compilation_config", None)
    pass_config = getattr(compilation, "pass_config", None)
    if pass_config is None:
        return
    if (
        getattr(pass_config, "fuse_rope_kvcache", None) is True
        or getattr(pass_config, "fuse_qk_norm_rope_kvcache", None) is True
    ):
        rope_max = getattr(pass_config, "rope_kvcache_fusion_max_token_num", None)
        if _is_positive_int(rope_max):
            breakpoints.add(rope_max)
    if getattr(pass_config, "fuse_allreduce_rms", None) is True:
        parallel = getattr(vllm_config, "parallel_config", None)
        tp_size = getattr(parallel, "tensor_parallel_size", None)
        if _is_positive_int(tp_size) and tp_size > 1:
            _extract_fi_allreduce_breakpoint(
                pass_config, vllm_config, tp_size, breakpoints
            )


def collect_dispatch_breakpoints(
    model: nn.Module | DispatchBreakpointProvider | None,
    vllm_config: "VllmConfig | None" = None,
    *,
    baseline_breakpoints: Sequence[int] = DEFAULT_DISPATCH_BREAKPOINTS,
) -> tuple[int, ...]:
    """Compute the sorted Common Refinement of active dispatch breakpoints."""
    breakpoints: set[int] = {b for b in baseline_breakpoints if _is_positive_int(b)}
    for obj in _iter_candidate_objects(model, vllm_config):
        _extract_object_breakpoints(obj, breakpoints)
    if vllm_config is not None:
        _extract_config_breakpoints(vllm_config, breakpoints)
    return tuple(sorted(breakpoints))


def collect_pre_capture_planners(
    model: nn.Module | Any | None,
    vllm_config: "VllmConfig | None" = None,
) -> tuple[CudagraphPreCapturePlanner, ...]:
    """Collect deduplicated per-shape pre-capture planners for `model`.

    When `model` is provided, only walk `model`'s own modules (plus TP
    communicators) so unrelated layers in `static_forward_context` (e.g.
    `prefill_context_kv_only` draft layers whose weights were freed) are not
    invoked during target-model capture.
    """
    planners: list[CudagraphPreCapturePlanner] = []
    seen_keys: set[Hashable] = set()
    for obj in _iter_candidate_objects(
        model, vllm_config, include_static_context=(model is None)
    ):
        if isinstance(obj, CudagraphPreCapturePlanner):
            key = obj.cudagraph_pre_capture_key()
            if key not in seen_keys:
                seen_keys.add(key)
                planners.append(obj)
    return tuple(planners)


def full_warmup_regime_key(
    desc: "BatchExecutionDescriptor",
    breakpoints: Sequence[int],
    *,
    exact_up_to: int = DEFAULT_SMALL_M_THRESHOLD,
) -> tuple[Any, ...]:
    """Compute the warmup equivalence-class key for a FULL capture descriptor.

    Batches with `num_tokens <= exact_up_to` remain exact singletons. Larger
    batches group by structural dimensions, Triton alignment (`%16/%8/%4/%2/%1`),
    and the Common Refinement interval index; descending capture order ensures
    the first warmed descriptor per class is strictly its largest representative.
    """
    num_tokens = desc.num_tokens
    if num_tokens <= exact_up_to:
        token_regime: tuple[Any, ...] = ("small", num_tokens)
    else:
        align_class = min(TRITON_MAX_ALIGNMENT, num_tokens & -num_tokens)
        token_regime = (align_class, interval_index(num_tokens, breakpoints))
    return (
        desc.uniform_token_count,
        desc.max_query_len,
        desc.num_ubatches,
        desc.num_active_loras,
        token_regime,
    )
