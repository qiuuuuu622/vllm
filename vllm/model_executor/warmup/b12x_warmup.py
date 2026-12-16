# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm b12x JIT kernels used by a loaded model."""

import time
from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.model_executor.warmup.scheduler import (
    estimate_shape_compile_weight,
    schedule_warmup_items_for_rank,
)
from vllm.platforms import current_platform
from vllm.utils.b12x import B12xWarmupUnit, b12x_warmup_token_counts

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _collect_warmup_units(
    model: torch.nn.Module,
    token_counts: tuple[int, ...],
    output_dtype: torch.dtype,
) -> Iterable[B12xWarmupUnit]:
    units: dict[object, B12xWarmupUnit] = {}
    for layer in model.modules():
        provider = getattr(layer, "b12x_warmup_provider", None)
        get_unit = getattr(provider, "get_b12x_warmup_unit", None)
        if not callable(get_unit):
            continue
        unit = get_unit(layer, token_counts, output_dtype)
        assert isinstance(unit, B12xWarmupUnit)
        units.setdefault(unit.key, unit)
    return units.values()


def _compile_warmup_units(
    units: Iterable[B12xWarmupUnit],
) -> Counter[str]:
    warmed: Counter[str] = Counter()
    ordered_units = schedule_warmup_items_for_rank(
        list(units),
        weight_fn=lambda unit: estimate_shape_compile_weight(unit.key),
    )
    with torch.inference_mode():
        for unit in ordered_units:
            unit.compile()
            warmed[unit.name] += 1
        if warmed:
            torch.accelerator.synchronize()
    return warmed


def b12x_warmup(worker: "Worker", cudagraph_capture_sizes: list[int]) -> None:
    if not current_platform.is_cuda():
        return
    if not current_platform.is_device_capability_family(120):
        return

    output_dtype = getattr(
        getattr(worker, "model_config", None),
        "dtype",
        torch.bfloat16,
    )
    if output_dtype not in (torch.bfloat16, torch.float16):
        output_dtype = torch.bfloat16
    compilation_config = worker.vllm_config.compilation_config
    compile_sizes = compilation_config.compile_sizes or []
    prefill_capture_sizes = (
        getattr(compilation_config, "prefill_cudagraph_capture_token_sizes", None) or ()
    )
    decode_req_sizes = (
        getattr(compilation_config, "decode_cudagraph_capture_request_sizes", None)
        or ()
    )
    speculative_config = getattr(worker.vllm_config, "speculative_config", None)
    max_spec = max(
        0, int(getattr(speculative_config, "num_speculative_tokens", None) or 0)
    )
    model_state = getattr(getattr(worker, "model_runner", None), "model_state", None)
    inner_sizes = (
        model_state.inner_cudagraph_capture_sizes()
        if model_state is not None
        and hasattr(model_state, "inner_cudagraph_capture_sizes")
        else ()
    )
    max_num_batched_tokens = worker.scheduler_config.max_num_batched_tokens
    max_tokens = max_num_batched_tokens
    max_num_scheduled_tokens = worker.scheduler_config.max_num_scheduled_tokens
    if max_num_scheduled_tokens is not None:
        max_tokens = max(max_tokens, max_num_scheduled_tokens)
    decode_spec_token_sizes = [
        req * (1 + k)
        for req in decode_req_sizes
        if isinstance(req, int) and not isinstance(req, bool) and req > 0
        for k in range(0, max_spec + 1)
        if 0 < req * (1 + k) <= max_tokens
    ]
    serving_sizes = [
        max_num_batched_tokens,
        *cudagraph_capture_sizes,
        *prefill_capture_sizes,
        *decode_spec_token_sizes,
        *inner_sizes,
        *(size for size in (320, 384) if size <= max_tokens),
        *(size for size in compile_sizes if isinstance(size, int)),
    ]
    token_counts = b12x_warmup_token_counts(
        max_tokens=max_tokens,
        cudagraph_capture_sizes=serving_sizes,
    )
    units: dict[object, B12xWarmupUnit] = {}
    # The drafter is outside the target's module tree.
    for model in (worker.get_model(), worker.get_draft_model()):
        if model is not None:
            for unit in _collect_warmup_units(model, token_counts, output_dtype):
                units.setdefault(unit.key, unit)
    start = time.perf_counter()
    warmed = _compile_warmup_units(units.values())
    for name, count in warmed.items():
        logger.info_once(
            "Warmed up %d b12x %s kernel signature(s) at %d token counts in %.2f s.",
            count,
            name,
            len(token_counts),
            time.perf_counter() - start,
        )
