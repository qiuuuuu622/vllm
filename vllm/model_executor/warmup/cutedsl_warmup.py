# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-disjoint two-pass & multi-worker CuTeDSL warmup and precompiler."""

from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import os
import sys
import time
import weakref
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vllm.logger import init_logger
from vllm.model_executor.warmup.scheduler import (
    estimate_shape_compile_weight,
    get_local_rank_and_world_size,
    split_two_pass_warmup_for_rank,
)
from vllm.utils.aot_cache_bundle import (
    compute_compile_worker_budget,
    configure_aot_cache_env,
    normalize_cute_dsl_arch,
    normalize_gpu_arch,
)

logger = init_logger(__name__)

CuTeDSLCompileFn = Callable[[], None]

_MODEL_PRESETS: dict[str, dict[str, int]] = {
    "kimi_k3": {
        "hidden_size": 7168,
        "num_experts": 384,
        "latent_dim": 3584,
        "top_k": 16,
    },
    "kimi_k31": {
        "hidden_size": 7168,
        "num_experts": 384,
        "latent_dim": 3584,
        "top_k": 16,
    },
    "deepseek_v41": {
        "hidden_size": 5120,
        "num_experts": 384,
        "latent_dim": 0,
        "top_k": 8,
    },
    "qwen3_moe": {"hidden_size": 4096, "num_experts": 128, "latent_dim": 0, "top_k": 8},
}


@dataclass(frozen=True, slots=True)
class CuTePrecompileSpec:
    """Picklable single-kernel CuTe-DSL AOT precompile job."""

    callable_qualname: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    name: str = ""


@dataclass(frozen=True, slots=True)
class CuTeDSLCompileUnit:
    name: str
    key: Hashable
    compile: CuTeDSLCompileFn
    precompile_spec: CuTePrecompileSpec | None = None


_CUTEDSL_WARMUP_PROVIDERS: weakref.WeakSet[object] = weakref.WeakSet()


def register_cutedsl_warmup_provider(provider: object) -> None:
    """Register an object that can expose CuTeDSL warmup compile units."""
    _CUTEDSL_WARMUP_PROVIDERS.add(provider)


def _iter_cutedsl_warmup_compile_units() -> Iterable[CuTeDSLCompileUnit]:
    for provider in tuple(_CUTEDSL_WARMUP_PROVIDERS):
        get_units = getattr(provider, "get_cutedsl_warmup_compile_units", None)
        if not callable(get_units):
            continue
        compile_units = get_units()
        if compile_units is None:
            continue
        for unit in compile_units:
            if not isinstance(unit, CuTeDSLCompileUnit):
                raise TypeError(
                    "get_cutedsl_warmup_compile_units must return "
                    "CuTeDSLCompileUnit objects"
                )
            yield unit


def _collect_unique_compile_units(
    compile_units: Iterable[CuTeDSLCompileUnit],
) -> list[CuTeDSLCompileUnit]:
    seen: set[Hashable] = set()
    unique: list[CuTeDSLCompileUnit] = []
    for unit in compile_units:
        if unit.key not in seen:
            seen.add(unit.key)
            unique.append(unit)
    return unique


def _is_cuda_initialized() -> bool:
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    return bool(
        cuda is not None
        and callable(getattr(cuda, "is_initialized", None))
        and cuda.is_initialized()
    )


def _run_spec_batch(
    batch: Sequence[CuTePrecompileSpec], env_up: dict[str, str]
) -> int:
    os.environ.update(env_up)
    with suppress(Exception):
        from vllm.utils import cute_dsl_aot_cache, cute_dsl_compile_cache

        cute_dsl_compile_cache.maybe_enable_cute_dsl_compile_cache()
        cute_dsl_aot_cache.maybe_enable_cute_dsl_aot_cache()
    for sp in batch:
        mod_n, _, attr = sp.callable_qualname.rpartition(".")
        getattr(importlib.import_module(mod_n), attr)(*sp.args, **sp.kwargs)
    return len(batch)


def precompile_cute_specs(
    specs: Sequence[CuTePrecompileSpec],
    *,
    cache_root: str | os.PathLike[str] | None = None,
    arch: str | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Compile `specs` in parallel across up to 64 worker processes (CUDA-safe)."""
    start = time.perf_counter()
    env_up = (
        configure_aot_cache_env(cache_root, compile_workers=workers)
        if cache_root is not None
        else {}
    )
    if arch:
        cute_arch = normalize_cute_dsl_arch(arch)
        env_up["CUTE_DSL_ARCH"] = os.environ["CUTE_DSL_ARCH"] = cute_arch
    if not specs:
        return {"compiled": 0, "workers": 0, "elapsed_s": 0.0}
    nw = min(len(specs), compute_compile_worker_budget(1, explicit_workers=workers))
    if nw <= 1:
        compiled = _run_spec_batch(specs, env_up)
    else:
        method = (
            "fork"
            if sys.platform.startswith("linux") and not _is_cuda_initialized()
            else "spawn"
        )
        shards = [list(specs[i::nw]) for i in range(nw) if specs[i::nw]]
        with mp.get_context(method).Pool(processes=len(shards)) as pool:
            compiled = sum(pool.starmap(_run_spec_batch, [(s, env_up) for s in shards]))
    return {
        "compiled": compiled,
        "workers": nw,
        "elapsed_s": time.perf_counter() - start,
    }


def _precompile_symbolic_tail(
    *,
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    max_token_ctas: int,
    top_k: int,
) -> None:
    import torch

    from vllm.models.kimi_k3.nvidia.ops.cute_dsl.latent_moe_tail import (
        allreduce_rmsnorm_reduce_scatter_early_exit as tm,
    )

    cap, shard = 128, hidden_dim // tp_size
    kw = dict(
        rank=rank,
        tp_size=tp_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        max_m=max_m,
        max_token_ctas=max_token_ctas,
        latent_output=torch.empty(
            (cap, latent_dim), dtype=torch.bfloat16, device="meta"
        ),
        routed_workspace=torch.empty(
            (3 * cap * tp_size * latent_dim // 2,), dtype=torch.float32, device="meta"
        ),
        routed_flags=torch.empty(9, dtype=torch.uint32, device="meta"),
        routed_multicast_ptr=0,
        shared_output=torch.empty(
            (cap, hidden_dim), dtype=torch.bfloat16, device="meta"
        ),
        shared_workspace=torch.empty(
            (3, cap, tp_size, shard), dtype=torch.bfloat16, device="meta"
        ),
        shared_flags=torch.empty(12, dtype=torch.int32, device="meta"),
        shared_peer_ptrs=torch.empty(tp_size, dtype=torch.int64, device="meta"),
        rms_eps=1e-6,
        fp32_internal=False,
    )
    if max_m >= 128:
        tm.compile_wide_flat_kernel(**kw)
    else:
        tm.compile_kernel(**kw, top_k=top_k)


def resolve_model_precompile_specs(
    model_config: str | os.PathLike[str] | Mapping[str, Any] | None,
    *,
    arch: str,
    tp: int = 8,
    ep: int = 1,
    max_tokens: int = 16384,
) -> list[CuTePrecompileSpec]:
    """Build per-rank TP/EP slice CuTe precompile specs from preset or `config.json`."""
    del ep
    if isinstance(model_config, Mapping):
        cfg = dict(model_config)
    elif (
        model_config is None
        or (k := str(model_config).strip().lower().replace("-", "_").replace(".", ""))
        in _MODEL_PRESETS
    ):
        cfg = dict(_MODEL_PRESETS["kimi_k31" if model_config is None else k])
    else:
        p = Path(model_config)
        cfg_file = p / "config.json" if p.is_dir() else p
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        tc = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
        num_exp = tc.get("n_routed_experts") or tc.get("num_experts") or 384
        cfg = {
            "hidden_size": int(tc.get("hidden_size", 7168)),
            "num_experts": int(num_exp),
            "latent_dim": int(tc.get("moe_latent_size", 0) or 0),
            "top_k": int(tc.get("num_experts_per_tok", 8)),
        }
    na = normalize_gpu_arch(arch) or ""
    hid, exp = int(cfg.get("hidden_size", 7168)), int(cfg.get("num_experts", 384))
    specs: list[CuTePrecompileSpec] = []
    if na.startswith("sm120"):
        specs.append(
            CuTePrecompileSpec(
                "vllm.model_executor.kernels.linear.cute_dsl.sm120_gate_gemm.precompile_sm120_gate_shape",
                kwargs={"n": exp, "k": hid, "max_tokens": max_tokens},
                name=f"sm120_gate_{exp}x{hid}",
            )
        )
    if na.startswith(("sm100", "sm103")) and (lat := int(cfg.get("latent_dim", 0))) > 0:
        for r in range(max(1, tp)):
            for m, c in ((1, 1), (4, 4), (16, 16), (128, 64)):
                specs.append(
                    CuTePrecompileSpec(
                        "vllm.model_executor.warmup.cutedsl_warmup._precompile_symbolic_tail",
                        kwargs={
                            "rank": r,
                            "tp_size": max(1, tp),
                            "latent_dim": lat,
                            "hidden_dim": hid,
                            "max_m": m,
                            "max_token_ctas": c,
                            "top_k": int(cfg.get("top_k", 16)),
                        },
                        name=f"tail_r{r}_m{m}",
                    )
                )
    return specs


def is_global_first_rank() -> bool:
    from vllm.distributed import is_global_first_rank as _is_first

    return _is_first()


def _compile_cutedsl_warmup_units(
    compile_units: Iterable[CuTeDSLCompileUnit],
    *,
    weight_fn: Callable[[CuTeDSLCompileUnit], float] | None = (
        lambda unit: estimate_shape_compile_weight(unit.key)
    ),
    local_rank: int | None = None,
    local_world_size: int | None = None,
    max_workers: int | None = None,
) -> int:
    import torch
    from tqdm import tqdm

    units = list(compile_units)
    if not units:
        return 0
    if local_rank is None or local_world_size is None:
        det_rank, det_world = get_local_rank_and_world_size()
        local_rank = det_rank if local_rank is None else local_rank
        local_world_size = det_world if local_world_size is None else local_world_size

    my_shard, peer_shards = split_two_pass_warmup_for_rank(
        units,
        weight_fn=weight_fn,
        local_rank=local_rank,
        local_world_size=local_world_size,
    )
    workers = compute_compile_worker_budget(
        local_world_size, explicit_workers=max_workers
    )
    specs = [u.precompile_spec for u in my_shard if u.precompile_spec is not None]
    if workers > 1 and len(specs) > 1:
        precompile_cute_specs(specs, workers=workers)

    ordered: list[CuTeDSLCompileUnit] = my_shard + peer_shards
    compiled = 0
    with torch.inference_mode():
        if max_workers is not None and max_workers > 1 and len(ordered) > 1:
            for phase in (my_shard, peer_shards):
                if not phase:
                    continue
                nw = min(int(max_workers), len(phase))
                with ThreadPoolExecutor(max_workers=nw) as pool:
                    for _ in pool.map(lambda u: u.compile(), phase):
                        compiled += 1
        else:
            iter_units: Iterable[CuTeDSLCompileUnit] = ordered
            if is_global_first_rank():
                iter_units = tqdm(iter_units, desc="Compiling CuTeDSL kernels")
            for unit in iter_units:
                unit.compile()
                compiled += 1
        torch.accelerator.synchronize()
    return compiled


def cutedsl_warmup() -> None:
    """Run CuTeDSL compile providers before serving."""
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        logger.debug("Skipping CuTeDSL warmup on non-CUDA platform.")
        return

    compile_units = _collect_unique_compile_units(_iter_cutedsl_warmup_compile_units())
    if not compile_units:
        logger.debug("Skipping CuTeDSL warmup because no compile units were requested.")
        return

    compile_units.sort(key=lambda unit: (unit.name, repr(unit.key)))
    logger.info_once(
        "Warming up CuTeDSL compile_units=%d names=%s.",
        len(compile_units),
        tuple(dict.fromkeys(unit.name for unit in compile_units)),
    )
    _compile_cutedsl_warmup_units(compile_units)
