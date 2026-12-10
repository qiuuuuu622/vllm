# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup warmup for SM120 Humming MoE Triton and GEMM tuning specializations.

Pre-compiles `indexed_gated_activation_{mxfp8,bf16}_kernel` across all
`ROWS_PER_CTA` regimes (1, 2, 4) and touches every reachable Humming `w13`/`w2`
tuning-table bucket up to the runner's scheduled token budget so live prefill
chunks never hit a first-launch module load or Triton compilation gap.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.humming.indexed_activation_quant import (  # noqa: E501
    _MXFP8_GROUP_SIZE,
    INDEXED_ACTIVATION_ROWS_PER_CTA,
    _indexed_gated_activation_bf16_kernel,
    _indexed_gated_activation_mxfp8_kernel,
    resolve_indexed_activation_quant,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    compile_triton_warmup,
)
from vllm.model_executor.warmup.scheduler import (
    estimate_shape_compile_weight,
    schedule_warmup_items_for_rank,
)
from vllm.model_executor.warmup.triton_specialization_warmup import _settle
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.import_utils import has_humming

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)
_TOPK_ID_DTYPES: tuple[torch.dtype, ...] = (torch.int32, torch.int64)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


@dataclass(frozen=True, slots=True)
class IndexedActivationWarmupSpec:
    """Deduplicated compile signature for indexed gated activation warmup."""

    hidden_dim: int
    quantize_mxfp8: bool
    params: tuple[bool, float, float, float]
    has_expert_map: bool
    input_dtype: torch.dtype


def reachable_tuning_bucket_samples(
    tuning_config: list[list[Any]],
    max_valid_shape_m: int,
) -> list[tuple[int, int]]:
    """Return `(valid_shape_m, block_m)` representatives for every distinct
    tuning-table bucket reachable within `(0, max_valid_shape_m]`."""
    if max_valid_shape_m <= 0:
        return []
    seen_cfgs: set[str] = set()
    samples: list[tuple[int, int]] = []
    for lower, upper, cfg in tuning_config:
        lo, rep_m = int(lower), min(int(upper), max_valid_shape_m)
        if lo >= max_valid_shape_m or rep_m <= lo:
            continue
        cfg_key = json.dumps(cfg, sort_keys=True)
        if cfg_key not in seen_cfgs:
            seen_cfgs.add(cfg_key)
            samples.append((rep_m, int(cfg.get("block_shape", (64,))[0])))
    return samples


def build_indexed_activation_warmup_jobs(
    spec: IndexedActivationWarmupSpec,
) -> list[tuple[Any, dict[str, Any]]]:
    """Build compile-only `(kernel, kwargs)` jobs covering `ROWS_PER_CTA=1/2/4`
    and aligned/unaligned `topk_ids` views for `spec`."""
    n = spec.hidden_dim
    clamped, limit, alpha, beta = spec.params
    base: dict[str, Any] = {
        "x_ptr": TritonWarmupTensor(spec.input_dtype, aligned=True),
        "num_rows": 256,
        "stride_xm": 2 * n,
        "stride_om": n,
        "N": n,
        "CLAMPED": clamped,
        "LIMIT": limit,
        "ALPHA": alpha,
        "BETA": beta,
        "HAS_EXPERT_MAP": spec.has_expert_map,
    }
    if spec.quantize_mxfp8:
        num_groups = n // _MXFP8_GROUP_SIZE
        padded_groups = math.ceil(num_groups / 4) * 4
        groups_per_tile = max(4, min(16, _next_pow2(num_groups)))
        kernel: Any = _indexed_gated_activation_mxfp8_kernel
        base.update(
            out_ptr=TritonWarmupTensor(torch.uint8, aligned=True),
            scales_ptr=TritonWarmupTensor(torch.uint8, aligned=True),
            stride_sm=padded_groups,
            NUM_GROUPS=num_groups,
            PADDED_GROUPS=padded_groups,
            GROUPS_PER_TILE=groups_per_tile,
            num_warps=4 if groups_per_tile >= 8 else 2,
        )
    else:
        kernel = _indexed_gated_activation_bf16_kernel
        base.update(
            out_ptr=TritonWarmupTensor(spec.input_dtype, aligned=True),
            BLOCK_N=min(1024, max(32, _next_pow2(n))),
            num_warps=4,
        )

    jobs: list[tuple[Any, dict[str, Any]]] = []
    for rows_per_cta in INDEXED_ACTIVATION_ROWS_PER_CTA:
        for id_dtype in _TOPK_ID_DTYPES:
            for aligned in (True, False):
                ids_ptr = TritonWarmupTensor(id_dtype, aligned=aligned)
                emap_ptr = (
                    TritonWarmupTensor(torch.int32, aligned=True)
                    if spec.has_expert_map
                    else ids_ptr
                )
                kw = {
                    **base,
                    "topk_ids_ptr": ids_ptr,
                    "expert_map_ptr": emap_ptr,
                    "ROWS_PER_CTA": rows_per_cta,
                }
                jobs.append((kernel, kw))
    return jobs


def _iter_humming_indexed_layers(
    models: tuple[torch.nn.Module | None, ...],
) -> list[tuple[torch.nn.Module, Any]]:
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )

    found: list[tuple[torch.nn.Module, Any]] = []
    for model in models:
        if model is None:
            continue
        for module in model.modules():
            qm = getattr(module, "quant_method", None)
            experts = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
            if isinstance(experts, HummingIndexedExperts):
                found.append((module, experts))
    return found


def _iter_humming_grouped_layers(
    models: tuple[torch.nn.Module | None, ...],
) -> list[tuple[torch.nn.Module, Any]]:
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingGroupedExperts,
    )

    found: list[tuple[torch.nn.Module, Any]] = []
    for model in models:
        if model is None:
            continue
        for module in model.modules():
            qm = getattr(module, "quant_method", None)
            experts = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
            if isinstance(experts, HummingGroupedExperts):
                found.append((module, experts))
    return found


_QUANT_TENSOR_ATTRS: tuple[str, ...] = (
    "w1_scale",
    "w2_scale",
    "w1_zp",
    "w2_zp",
    "w1_bias",
    "w2_bias",
    "g1_alphas",
    "g2_alphas",
    "w1_input_scale",
    "w2_input_scale",
    "w1_input_scale_2",
    "w2_input_scale_2",
)


def _has_freed_weights(module: torch.nn.Module) -> bool:
    """Return True when a module's MoE weights were freed to 0-element
    tensors (e.g. DSpark `prefill_context_kv_only` draft models)."""
    for attr in ("w13_weight", "w2_weight"):
        t = getattr(module, attr, None)
        if isinstance(t, torch.Tensor) and t.numel() == 0:
            return True
    return False


def _has_live_humming_weights(module: torch.nn.Module, experts: Any) -> bool:
    """Return True iff `module` holds live 3D CUDA MoE weights and intact
    quantization tensors required by `HummingIndexedExperts`."""
    w13 = getattr(module, "w13_weight", None)
    w2 = getattr(module, "w2_weight", None)
    if not (
        isinstance(w13, torch.Tensor)
        and isinstance(w2, torch.Tensor)
        and w13.is_cuda
        and w2.is_cuda
        and not w13.is_meta
        and not w2.is_meta
        and w13.dim() == 3
        and w2.dim() == 3
        and w13.numel() > 0
        and w2.numel() > 0
    ):
        return False
    qcfg = getattr(experts, "quant_config", None)
    if qcfg is not None:
        for attr in _QUANT_TENSOR_ATTRS:
            t = getattr(qcfg, attr, None)
            if isinstance(t, torch.Tensor) and (t.is_meta or t.numel() == 0):
                return False
    return True


def _collect_indexed_activation_specs(
    layers: list[tuple[torch.nn.Module, Any]],
) -> list[IndexedActivationWarmupSpec]:
    specs: dict[IndexedActivationWarmupSpec, None] = {}
    for module, experts in layers:
        if _has_freed_weights(module):
            continue
        activation = (
            getattr(module, "activation", None) or experts.moe_config.activation
        )
        hidden_dim = int(experts.moe_config.intermediate_size_per_partition)
        plan = resolve_indexed_activation_quant(
            experts.humming_configs["w2"],
            activation,
            experts.activation_config,
            hadamard_block_size=experts.quant_config.w2_hadamard_block_size,
            scatter_idx=None,
            num_valid_tokens=None,
            hidden_dim=hidden_dim,
        )
        if plan is not None:
            spec = IndexedActivationWarmupSpec(
                hidden_dim=hidden_dim,
                quantize_mxfp8=plan.quantize_mxfp8,
                params=plan.params,
                has_expert_map=experts.num_experts != experts.global_num_experts,
                input_dtype=experts.moe_config.in_dtype,
            )
            specs.setdefault(spec, None)
    return list(specs)


def _warm_humming_indexed_buckets(
    layers: list[tuple[torch.nn.Module, Any]],
    max_tokens: int,
) -> int:
    """Touch every reachable `w13` and `w2` Humming tuning bucket with an `M=1`
    launch so CUDA loads each fatbin instantiation during startup."""
    seen: set[tuple[Any, ...]] = set()
    launched = 0
    for module, experts in layers:
        if not _has_live_humming_weights(module, experts):
            continue
        w13 = module.w13_weight
        w2 = module.w2_weight
        moe_cfg = experts.moe_config
        top_k = int(moe_cfg.experts_per_token)
        max_m = math.ceil(
            max_tokens * top_k * experts.num_experts / experts.global_num_experts
        )
        pending: dict[str, tuple[tuple[Any, ...], list[tuple[int, int]]]] = {}
        for sub, w, cfg, cfg_str in (
            ("w13", w13, experts.w13_tuning_config, experts.w13_tuning_config_str),
            ("w2", w2, experts.w2_tuning_config, experts.w2_tuning_config_str),
        ):
            key = (
                sub,
                tuple(w.shape),
                repr(experts.humming_configs[sub]),
                experts.compute_config_str,
                cfg_str,
            )
            todo = schedule_warmup_items_for_rank(
                [
                    s
                    for s in reachable_tuning_bucket_samples(cfg, max_m)
                    if (*key, s) not in seen
                ],
                weight_fn=estimate_shape_compile_weight,
            )
            if todo:
                pending[sub] = (key, todo)
        if pending:
            activation = getattr(module, "activation", None) or moe_cfg.activation
            launched += experts.warm_tuning_buckets(
                w13, w2, activation, getattr(module, "expert_map", None), pending, seen
            )
    if launched:
        torch.accelerator.synchronize()
    return launched


def humming_warmup(worker: Worker) -> None:
    """Warm SM120 Humming indexed/grouped MoE Triton kernels and GEMM buckets."""
    if (
        not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
        or not has_humming()
    ):
        return
    models = (worker.get_model(), worker.get_draft_model())
    indexed_layers = _iter_humming_indexed_layers(models)
    grouped_layers = _iter_humming_grouped_layers(models)
    bucket_layers = indexed_layers + grouped_layers
    if not bucket_layers:
        return

    start, triton_jobs = time.perf_counter(), 0
    if HAS_TRITON and indexed_layers:
        specs = _collect_indexed_activation_specs(indexed_layers)
        jobs = schedule_warmup_items_for_rank(
            [j for s in specs for j in build_indexed_activation_warmup_jobs(s)],
            weight_fn=lambda job: estimate_shape_compile_weight(job[1]),
        )
        if jobs:
            fns = list(dict.fromkeys(fn for fn, _ in jobs))

            def _compile() -> None:
                for fn, kw in jobs:
                    fn.run(grid=(1,), warmup=True, **kw)

            compile_triton_warmup(_compile, len(jobs))
            with suppress(Exception):
                from triton.runtime.driver import driver

                _settle(fns, driver.active.get_current_device())
            triton_jobs = len(jobs)

    max_tokens = int(worker.scheduler_config.max_num_batched_tokens)
    max_sched = getattr(worker.scheduler_config, "max_num_scheduled_tokens", None)
    if max_sched is not None:
        max_tokens = max(max_tokens, int(max_sched))

    with torch.inference_mode():
        buckets_warmed = _warm_humming_indexed_buckets(bucket_layers, max_tokens)

    if triton_jobs or buckets_warmed:
        logger.info_once(
            "Warmed up Humming SM120 MoE (%d indexed-activation Triton "
            "specializations, %d GEMM tuning buckets) in %.2f s.",
            triton_jobs,
            buckets_warmed,
            time.perf_counter() - start,
        )
