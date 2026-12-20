# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safe live CUDA graph release and recapture for `GPUWorker.hot_reload_tune`."""

from __future__ import annotations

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


def _speculator_graph_managers(speculator: Any) -> list[CudaGraphManager]:
    if speculator is None:
        return []
    return [
        attr
        for attr in vars(speculator).values()
        if isinstance(attr, CudaGraphManager)
    ]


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
                    use_aux_hidden_state_outputs=(
                        runner.use_aux_hidden_state_outputs
                    ),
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
) -> bool:
    """Release and recapture CUDA graphs on a live `GPUWorker`.

    When `recapture_modes` is None, all captured subsystems (main FULL/PIECEWISE
    graphs, inner model_state graphs, speculator graphs, and encoder graphs) are
    recaptured via `model_runner.capture_model()`. When `recapture_modes` is a
    non-empty subset of `{"full", "piecewise", "inner", "speculator", "encoder"}`,
    only those subsystems are released and recaptured.
    """
    runner = getattr(worker, "model_runner", None)
    if worker.model_config.enforce_eager or runner is None:
        return False
    if not runner.needs_cudagraph_capture():
        return False

    manager = runner.cudagraph_manager
    speculator = getattr(runner, "speculator", None)
    spec_managers = _speculator_graph_managers(speculator)

    if recapture_modes is None:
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

    modes = set(recapture_modes)
    recapture_full = "full" in modes
    recapture_piecewise = "piecewise" in modes
    recapture_inner = "inner" in modes
    recapture_speculator = "speculator" in modes
    recapture_encoder = "encoder" in modes

    selected_descs: dict[CUDAGraphMode, list[Any]] = {}
    if manager is not None:
        if recapture_full and CUDAGraphMode.FULL in manager._capture_descs:
            selected_descs[CUDAGraphMode.FULL] = manager._capture_descs[
                CUDAGraphMode.FULL
            ]
        if (
            recapture_piecewise
            and CUDAGraphMode.PIECEWISE in manager._capture_descs
        ):
            selected_descs[CUDAGraphMode.PIECEWISE] = manager._capture_descs[
                CUDAGraphMode.PIECEWISE
            ]

    will_capture_inner = recapture_inner and runner.model_state.has_inner_cudagraphs()
    will_capture_encoder = (
        recapture_encoder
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
        manager.graphs.clear()
        manager._warmed_full_regimes.clear()
        if hasattr(manager, "logits_descs"):
            manager.logits_descs.clear()
    if CUDAGraphMode.PIECEWISE in selected_descs:
        CUDAGraphWrapper.clear_all_graphs()
        BreakableCUDAGraphWrapper.clear_all_graphs()
    if will_capture_inner and hasattr(runner.model_state, "release_inner_cudagraphs"):
        runner.model_state.release_inner_cudagraphs()
    if will_capture_encoder:
        runner.model_state.encoder_runner.clear()
    if will_capture_spec:
        for spec_mgr in spec_managers:
            spec_mgr.release_graphs()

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
        lock_workspace()
