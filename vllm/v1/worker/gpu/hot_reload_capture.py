# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safe live CUDA graph release and recapture for `GPUWorker.hot_reload_tune`."""

from __future__ import annotations

import datetime
import gc
from typing import TYPE_CHECKING, Any

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.eplb_utils import preserve_serving_state
from vllm.v1.worker.gpu.lora_utils import create_lora_capture_hook
from vllm.v1.worker.workspace import lock_workspace, unlock_workspace

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

logger = init_logger(__name__)


def _filter_descs_by_sizes(descs: list[Any], size_set: set[int]) -> list[Any]:
    """Select descriptors matching `size_set` by exact `num_tokens` or `num_reqs`,
    falling back to the smallest covering bucket for any unmatched requested size."""
    selected: list[Any] = []
    matched_inputs: set[int] = set()
    for desc in descs:
        tok = getattr(desc, "num_tokens", None)
        req = getattr(desc, "num_reqs", None)
        hit = False
        if tok in size_set:
            matched_inputs.add(tok)
            hit = True
        if req is not None and req in size_set:
            matched_inputs.add(req)
            hit = True
        if hit:
            selected.append(desc)

    unmatched = sorted(size_set - matched_inputs)
    if unmatched:
        seen_ids = {id(d) for d in selected}
        asc_by_reqs = sorted(
            (d for d in descs if getattr(d, "num_reqs", None) is not None),
            key=lambda d: (d.num_reqs, d.num_tokens),
        )
        asc_by_toks = sorted(
            (
                d
                for d in descs
                if getattr(d, "num_tokens", None) is not None
                and getattr(d, "uniform_token_count", None) is None
            ),
            key=lambda d: d.num_tokens,
        )
        for s in unmatched:
            covered_groups: set[tuple[Any, ...]] = set()
            for d in asc_by_reqs:
                grp = (
                    getattr(d, "uniform_token_count", None),
                    getattr(d, "num_active_loras", 0),
                    getattr(d, "num_ubatches", 1),
                )
                if grp not in covered_groups and d.num_reqs >= s:
                    covered_groups.add(grp)
                    if id(d) not in seen_ids:
                        seen_ids.add(id(d))
                        selected.append(d)
            covered_loras: set[int] = set()
            for d in asc_by_toks:
                lora = getattr(d, "num_active_loras", 0)
                if lora not in covered_loras and d.num_tokens >= s:
                    covered_loras.add(lora)
                    if id(d) not in seen_ids:
                        seen_ids.add(id(d))
                        selected.append(d)
    return selected


def _evict_manager_descs(manager: Any, descs: list[Any]) -> None:
    graphs = getattr(manager, "graphs", None)
    warmed = getattr(manager, "_warmed_full_regimes", None)
    logits_descs = getattr(manager, "logits_descs", None)
    inter_rows = getattr(manager, "intermediate_tensor_rows", None)
    regime_fn = getattr(manager, "_warmup_regime_key", None)
    for desc in descs:
        if isinstance(graphs, dict):
            graphs.pop(desc, None)
        if isinstance(warmed, set) and callable(regime_fn):
            warmed.discard(regime_fn(desc))
        if isinstance(logits_descs, set):
            logits_descs.discard(desc)
        if isinstance(inter_rows, dict):
            inter_rows.pop(desc, None)


def _select_speculator_descs(
    spec_managers: list[CudaGraphManager], size_set: set[int]
) -> dict[int, dict[CUDAGraphMode, list[Any]]]:
    saved: dict[int, dict[CUDAGraphMode, list[Any]]] = {}
    for sm in spec_managers:
        orig = dict(getattr(sm, "_capture_descs", {}) or {})
        saved[id(sm)] = orig
        filtered: dict[CUDAGraphMode, list[Any]] = {}
        for mode, mdescs in orig.items():
            sub = _filter_descs_by_sizes(list(mdescs), size_set)
            if sub:
                filtered[mode] = sub
                if mode == CUDAGraphMode.FULL:
                    _evict_manager_descs(sm, sub)
        sm._capture_descs = filtered
    return saved


def _speculator_graph_managers(speculator: Any) -> list[CudaGraphManager]:
    if speculator is None:
        return []
    return [
        attr for attr in vars(speculator).values() if isinstance(attr, CudaGraphManager)
    ]


_PRE_CAPTURE_BARRIER_TIMEOUT_S = 30.0


def _await_pre_capture_cpu_barrier(
    worker: GPUWorker, timeout_s: float = _PRE_CAPTURE_BARRIER_TIMEOUT_S
) -> None:
    """Verify lockstep readiness across peer ranks on a CPU Gloo group before
    launching GPU collectives inside CUDA graph warmup/capture."""
    if not torch.distributed.is_initialized():
        return
    from vllm.distributed import parallel_state

    ep_grp = getattr(parallel_state, "_EP", None)
    world_grp = getattr(parallel_state, "_WORLD", None)
    inner_dp_grp = getattr(parallel_state, "_INNER_DP_WORLD", None)
    tp_grp = getattr(parallel_state, "_TP", None)
    dp_size = int(
        getattr(
            getattr(getattr(worker, "vllm_config", None), "parallel_config", None),
            "data_parallel_size",
            1,
        )
    )

    cpu_group = None
    if ep_grp is not None and getattr(ep_grp, "world_size", 1) > 1:
        if (
            world_grp is not None
            and getattr(world_grp, "world_size", 1) >= ep_grp.world_size
            and getattr(world_grp, "cpu_group", None) is not None
        ):
            cpu_group = world_grp.cpu_group
        else:
            cpu_group = getattr(ep_grp, "cpu_group", None)
    elif (
        dp_size <= 1
        and world_grp is not None
        and getattr(world_grp, "world_size", 1) > 1
    ):
        cpu_group = getattr(world_grp, "cpu_group", None)
    elif inner_dp_grp is not None and getattr(inner_dp_grp, "world_size", 1) > 1:
        cpu_group = getattr(inner_dp_grp, "cpu_group", None)
    elif tp_grp is not None and getattr(tp_grp, "world_size", 1) > 1:
        cpu_group = getattr(tp_grp, "cpu_group", None)

    if cpu_group is None:
        return
    size_fn = getattr(cpu_group, "size", None)
    if callable(size_fn) and size_fn() <= 1:
        return

    try:
        torch.distributed.monitored_barrier(
            group=cpu_group,
            timeout=datetime.timedelta(seconds=timeout_s),
            wait_all_ranks=True,
        )
    except NotImplementedError:
        torch.distributed.barrier(group=cpu_group)


def _switch_graph_pools(
    *,
    manager: Any,
    spec_managers: list[CudaGraphManager],
    update_global: bool,
    update_manager: bool,
    update_wrappers: bool,
    update_speculators: bool,
) -> None:
    """Assign a fresh CUDA graph pool handle to recaptured components.

    Libraries may retain capture-time tensors after graphs are dropped,
    preventing the old pool from resetting cleanly (c10 allocator
    ``use_count > 0`` assert). Capturing into a fresh pool avoids this while
    keeping untouched graphs pinned to their existing pool.
    """
    platform_cls = type(current_platform)
    if platform_cls._global_graph_pool is None:
        return
    new_pool = current_platform.graph_pool_handle()
    if update_global:
        platform_cls._global_graph_pool = new_pool
    if update_manager and manager is not None and manager.pool is not None:
        manager.pool = new_pool
    if update_speculators:
        for spec_mgr in spec_managers:
            if spec_mgr.pool is not None:
                spec_mgr.pool = new_pool
    if update_wrappers:
        wrappers: list[Any] = [
            *CUDAGraphWrapper._all_instances,
            *BreakableCUDAGraphWrapper._all_instances,
        ]
        for wrapper in wrappers:
            wrapper.graph_pool = new_pool


def _capture_selected_subsystems(
    worker: GPUWorker,
    *,
    manager: Any,
    selected_descs: dict[CUDAGraphMode, list[Any]],
    recapture_inner: bool,
    recapture_speculator: bool,
    recapture_encoder: bool,
) -> bool:
    runner = worker.model_runner
    did_capture = False
    with runner.maybe_setup_dummy_loras(runner.lora_config):
        if (
            recapture_encoder
            and runner.model_state.supports_mm_inputs
            and runner.model_state.encoder_runner.has_cudagraph()
        ):
            runner.model_state.encoder_runner.capture()
            did_capture = True

        input_buffers = (
            runner.pcp_manager.input_buffers
            if runner.pcp_manager is not None
            else runner.input_buffers
        )

        if manager is not None and selected_descs:
            saved_descs = manager._capture_descs
            manager._capture_descs = selected_descs
            try:
                manager.capture(
                    runner.model,
                    runner.model_state,
                    input_buffers,
                    runner.intermediate_tensors,
                    runner.block_tables,
                    runner.attn_groups,
                    runner.kv_cache_config,
                    pcp_manager=runner.pcp_manager,
                    use_aux_hidden_state_outputs=(runner.use_aux_hidden_state_outputs),
                    lora_capture_hook=create_lora_capture_hook(
                        runner.lora_config, runner
                    ),
                    pp_handler=runner.pp_handler,
                    capture_logits=(
                        runner.batch_sharder is None
                        and runner.vocab_sharded_verifier is None
                        and runner.pcp_manager is None
                        and runner.lora_config is None
                        and not (
                            runner.is_dsv41_cache_only_prefill
                            or runner.is_dsv41_encoder_only_prefill
                        )
                    ),
                )
            finally:
                manager._capture_descs = saved_descs
            did_capture = True

        if recapture_inner and runner.model_state.has_inner_cudagraphs():
            runner.model_state.capture_inner_cudagraphs(
                input_buffers,
                runner.block_tables,
                runner.attn_groups,
                runner.kv_cache_config,
                manager.capture_stream if manager is not None else None,
            )
            did_capture = True

        if recapture_speculator and runner.speculator is not None:
            with runner.draft_context():
                runner.speculator.capture()
            did_capture = True

    runner.kv_connector.reset_capture_state()
    torch.accelerator.empty_cache()
    return did_capture


@torch.inference_mode()
def recapture_gpu_worker_cudagraphs(
    worker: GPUWorker,
    recapture_modes: list[str] | None = None,
    *,
    recapture_sizes: list[int] | None = None,
    lazy_recapture: bool = False,
) -> bool:
    """Release and recapture (or lazily invalidate) CUDA graphs on a live `GPUWorker`.

    When `recapture_sizes` is provided, only descriptors matching those batch/token
    buckets are evicted and recaptured. When `lazy_recapture` is True, affected
    cached graph entries are invalidated in <10ms without immediate capture:
    PIECEWISE wrappers run one eager warmup hit (outside stream capture) and lazily
    capture on the second hit, while FULL graphs fall back safely via `dispatch()`.
    """
    runner = getattr(worker, "model_runner", None)
    if worker.model_config.enforce_eager or runner is None:
        return False
    if not runner.needs_cudagraph_capture():
        return False

    manager = runner.cudagraph_manager
    speculator = getattr(runner, "speculator", None)
    spec_managers = _speculator_graph_managers(speculator)
    size_set = set(recapture_sizes) if recapture_sizes else None

    if recapture_modes is None and size_set is None and not lazy_recapture:
        _await_pre_capture_cpu_barrier(worker)
        torch.accelerator.synchronize()
        if manager is not None:
            manager.release_graphs()
            if hasattr(manager, "logits_descs"):
                manager.logits_descs.clear()
        if hasattr(runner.model_state, "release_inner_cudagraphs"):
            runner.model_state.release_inner_cudagraphs()
        if (
            runner.model_state.supports_mm_inputs
            and runner.model_state.encoder_runner.has_cudagraph()
        ):
            runner.model_state.encoder_runner.clear()
        for spec_mgr in spec_managers:
            spec_mgr.release_graphs()
        CUDAGraphWrapper.clear_all_graphs()
        BreakableCUDAGraphWrapper.clear_all_graphs()

        gc.collect()
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        _switch_graph_pools(
            manager=manager,
            spec_managers=spec_managers,
            update_global=True,
            update_manager=True,
            update_wrappers=True,
            update_speculators=True,
        )

        unlock_workspace()
        try:
            with (
                set_current_vllm_config(worker.vllm_config),
                runner.eplb.suppress(),
                preserve_serving_state(runner),
                worker._get_cudagraph_capture_context(),
            ):
                runner.capture_model()
        finally:
            lock_workspace()
        return True

    effective_modes = (
        set(recapture_modes)
        if recapture_modes is not None
        else {"full", "piecewise", "inner", "speculator", "encoder"}
    )
    recapture_full = "full" in effective_modes
    recapture_piecewise = "piecewise" in effective_modes
    recapture_inner = "inner" in effective_modes and size_set is None
    recapture_speculator = "speculator" in effective_modes
    recapture_encoder = "encoder" in effective_modes and size_set is None

    selected_descs: dict[CUDAGraphMode, list[Any]] = {}
    if manager is not None:
        if recapture_full and CUDAGraphMode.FULL in manager._capture_descs:
            full_descs = list(manager._capture_descs[CUDAGraphMode.FULL])
            if size_set is not None:
                full_descs = _filter_descs_by_sizes(full_descs, size_set)
            if full_descs:
                selected_descs[CUDAGraphMode.FULL] = full_descs
        if recapture_piecewise and CUDAGraphMode.PIECEWISE in manager._capture_descs:
            pw_descs = list(manager._capture_descs[CUDAGraphMode.PIECEWISE])
            if size_set is not None:
                pw_descs = _filter_descs_by_sizes(pw_descs, size_set)
            if pw_descs:
                selected_descs[CUDAGraphMode.PIECEWISE] = pw_descs

    will_capture_inner = (
        recapture_inner
        and not lazy_recapture
        and runner.model_state.has_inner_cudagraphs()
    )
    will_capture_encoder = (
        recapture_encoder
        and not lazy_recapture
        and runner.model_state.supports_mm_inputs
        and runner.model_state.encoder_runner.has_cudagraph()
    )
    will_capture_spec = recapture_speculator and speculator is not None

    if not (
        selected_descs
        or will_capture_inner
        or will_capture_encoder
        or will_capture_spec
    ):
        return False

    torch.accelerator.synchronize()
    if CUDAGraphMode.FULL in selected_descs and manager is not None:
        if size_set is None:
            manager.graphs.clear()
            manager._warmed_full_regimes.clear()
            if hasattr(manager, "logits_descs"):
                manager.logits_descs.clear()
        else:
            _evict_manager_descs(manager, selected_descs[CUDAGraphMode.FULL])
    if CUDAGraphMode.PIECEWISE in selected_descs:
        if size_set is None:
            CUDAGraphWrapper.clear_all_graphs(defer_capture_once=lazy_recapture)
            BreakableCUDAGraphWrapper.clear_all_graphs(
                defer_capture_once=lazy_recapture
            )
        else:
            pw_tokens = {
                getattr(d, "num_tokens", s)
                for d, s in zip(
                    selected_descs[CUDAGraphMode.PIECEWISE],
                    selected_descs[CUDAGraphMode.PIECEWISE],
                )
                if getattr(d, "num_tokens", None) is not None
            } | size_set
            CUDAGraphWrapper.clear_graphs_for_sizes(
                pw_tokens, defer_capture_once=lazy_recapture
            )
            BreakableCUDAGraphWrapper.clear_graphs_for_sizes(
                pw_tokens, defer_capture_once=lazy_recapture
            )
    if will_capture_inner and hasattr(runner.model_state, "release_inner_cudagraphs"):
        runner.model_state.release_inner_cudagraphs()
    if will_capture_encoder:
        runner.model_state.encoder_runner.clear()

    saved_spec_descs: dict[int, dict[CUDAGraphMode, list[Any]]] = {}
    if will_capture_spec:
        if size_set is None:
            for spec_mgr in spec_managers:
                spec_mgr.release_graphs()
        else:
            saved_spec_descs = _select_speculator_descs(spec_managers, size_set)
            if not any(sm._capture_descs for sm in spec_managers):
                for sm in spec_managers:
                    sm._capture_descs = saved_spec_descs[id(sm)]
                saved_spec_descs.clear()
                will_capture_spec = False
                if not (selected_descs or will_capture_inner or will_capture_encoder):
                    return False

    gc.collect()
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    _switch_graph_pools(
        manager=manager,
        spec_managers=spec_managers,
        update_global=will_capture_inner or will_capture_encoder,
        update_manager=CUDAGraphMode.FULL in selected_descs,
        update_wrappers=CUDAGraphMode.PIECEWISE in selected_descs,
        update_speculators=will_capture_spec,
    )

    if lazy_recapture:
        for sm in spec_managers:
            if id(sm) in saved_spec_descs:
                sm._capture_descs = saved_spec_descs[id(sm)]
        return True

    _await_pre_capture_cpu_barrier(worker)
    unlock_workspace()
    try:
        with (
            set_current_vllm_config(worker.vllm_config),
            runner.eplb.suppress(),
            preserve_serving_state(runner),
            worker._get_cudagraph_capture_context(),
        ):
            return _capture_selected_subsystems(
                worker,
                manager=manager,
                selected_descs=selected_descs,
                recapture_inner=will_capture_inner,
                recapture_speculator=will_capture_spec,
                recapture_encoder=will_capture_encoder,
            )
    finally:
        for sm in spec_managers:
            if id(sm) in saved_spec_descs:
                sm._capture_descs = saved_spec_descs[id(sm)]
        lock_workspace()
