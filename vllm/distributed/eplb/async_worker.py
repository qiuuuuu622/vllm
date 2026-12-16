# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The async worker that transfers experts in the background."""

import threading
import time
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.distributed.parallel_state import get_eplb_group
from vllm.logger import init_logger

from .eplb_utils import CpuGpuEvent, device_stream
from .migration_scheduler import schedule_migration_batches_for_layers
from .policy import PhasedEplbStats
from .policy_process import EplbPolicyProcess, EplbPolicyProcessError
from .rebalance_execute import AsyncEplbLayerResult, transfer_layer

if TYPE_CHECKING:
    from .eplb_state import EplbModelState, EplbState

logger = init_logger(__name__)


def start_async_worker(
    state: "EplbState",
    is_profile: bool = False,
) -> threading.Thread:
    rank = get_eplb_group().device_group.rank()
    device_index = state.device_index
    assert state.is_async

    if not is_profile:
        state.policy_process = EplbPolicyProcess(state.policy)

    def thread_target() -> None:
        try:
            assert device_index is not None
            torch.accelerator.set_device_index(device_index)
            stream = torch.Stream(device=torch.accelerator.current_accelerator())
            transfer_run_periodically(
                state=state,
                stream=stream,
                is_profile=is_profile,
            )
        except Exception as exc:
            state.async_worker_error = exc
            logger.exception("async loop error (Rank %d): %s", rank, str(exc))
        finally:
            if state.policy_process is not None:
                state.policy_process.close()

    thread = threading.Thread(target=thread_target, daemon=True)
    try:
        thread.start()
    except BaseException:
        if state.policy_process is not None:
            state.policy_process.close()
        state.policy_process = None
        raise
    return thread


def run_rebalance_experts(
    model_state: "EplbModelState",
    eplb_state: "EplbState",
    physical_to_logical_map_cpu: torch.Tensor,
    stream: torch.Stream,
) -> torch.Tensor:
    assert model_state.eplb_stats is not None
    eplb_stats = model_state.eplb_stats

    # Move the global expert load window to CPU for computation.
    with device_stream(stream):
        eplb_stats.global_expert_load_window = (
            eplb_stats.global_expert_load_window.cpu()
        )
        if isinstance(eplb_stats, PhasedEplbStats):
            eplb_stats.prefill_expert_load_window = (
                eplb_stats.prefill_expert_load_window.cpu()
            )
    # Compute new expert mappings for the model
    policy = eplb_state.policy_process or eplb_state.policy
    new_physical_to_logical_map = policy.rebalance_experts(
        eplb_stats,
        physical_to_logical_map_cpu,
    )
    assert new_physical_to_logical_map.device == torch.device("cpu")

    return new_physical_to_logical_map


def transfer_run_periodically(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool = False,
) -> None:
    rank = get_eplb_group().device_group.rank()
    while not state.async_worker_stop.is_set():
        try:
            if not state.rearrange_event.wait(stream=stream, timeout=0.1):
                continue
            if state.async_worker_stop.is_set():
                return
            _transfer_cycle(state, stream, is_profile)
        except Exception as exc:
            if state.async_worker_stop.is_set():
                return
            if isinstance(exc, EplbPolicyProcessError) or not (
                state.parallel_config.enable_fault_tolerance
            ):
                raise
            # FT keeps the thread alive so EPLB can resume after a retry.
            logger.exception(
                "async loop error (Rank %d); continuing under fault tolerance",
                rank,
            )


def _restart_policy_process(state: "EplbState") -> None:
    """Replace a failed policy process; compute in-process if that fails too."""
    if state.policy_process is not None:
        state.policy_process.close()
    try:
        state.policy_process = EplbPolicyProcess(state.policy)
    except Exception:
        logger.exception(
            "EPLB policy process restart failed; computing the policy in-process"
        )
        state.policy_process = None


_MAX_LAYERS_BYPASS_IMBALANCE = 1.5


def _select_layers_to_migrate_with_meta(
    old_physical_to_logical_map: torch.Tensor,
    new_physical_to_logical_map: torch.Tensor,
    logical_loads: torch.Tensor,
    ep_size: int,
    min_rearrange_gain: float,
    min_layer_gain: float,
    max_layers_per_cycle: int,
    model_name: str = "",
    log_rank0: bool = False,
    max_layers_bypass_imbalance: float = _MAX_LAYERS_BYPASS_IMBALANCE,
) -> tuple[list[int], bool]:
    """Deterministically select MoE layers to migrate and report cap bypass.

    Applies:
    1. Post-policy aggregate actual gain gate against `min_rearrange_gain`.
    2. Per-layer gain filter (`min_layer_gain`) and unchanged-layer skip.
    3. Optional top-K selection (`max_layers_per_cycle`), sorted descending by
       `old_imb[l] - new_imb[l]` with deterministic layer-index tie-breaking.
       Bypassed when aggregate imbalance `cur_imb >= max_layers_bypass_imbalance`
       (cold-start or major regime shift) so all skewed layers heal in one cycle.
    """
    num_layers = old_physical_to_logical_map.shape[0]
    if ep_size <= 1 or not bool((old_physical_to_logical_map >= 0).all()):
        return list(range(num_layers)), False

    from .eplb_state import per_layer_rank_load_imbalance_stats

    old_layer_imbs, cur_imb, cur_worst = per_layer_rank_load_imbalance_stats(
        old_physical_to_logical_map, logical_loads, ep_size
    )
    new_layer_imbs, prop_imb, prop_worst = per_layer_rank_load_imbalance_stats(
        new_physical_to_logical_map, logical_loads, ep_size
    )
    actual_gain = (cur_imb - prop_imb) / cur_imb if cur_imb > 0 else 0.0
    if actual_gain < min_rearrange_gain:
        if log_rank0:
            logger.info(
                "[EPLB] Abort async rearrange of %s: imbalance %.4f -> %.4f "
                "(worst layer %.4f -> %.4f, actual gain %.1f%% < %.1f%%)",
                model_name,
                cur_imb,
                prop_imb,
                cur_worst,
                prop_worst,
                100 * actual_gain,
                100 * min_rearrange_gain,
            )
        return [], False

    candidates: list[tuple[float, int]] = []
    for layer_idx in range(num_layers):
        if torch.equal(
            old_physical_to_logical_map[layer_idx],
            new_physical_to_logical_map[layer_idx],
        ):
            continue
        old_i = float(old_layer_imbs[layer_idx].item())
        new_i = float(new_layer_imbs[layer_idx].item())
        layer_rel_gain = (old_i - new_i) / old_i if old_i > 0 else 0.0
        if layer_rel_gain < min_layer_gain:
            continue
        candidates.append((old_i - new_i, layer_idx))

    cap_bypassed = (
        max_layers_per_cycle > 0
        and max_layers_bypass_imbalance > 0
        and cur_imb >= max_layers_bypass_imbalance
    )
    if max_layers_per_cycle > 0 and not cap_bypassed:
        candidates.sort(key=lambda item: (-item[0], item[1]))
        selected = [layer_idx for _, layer_idx in candidates[:max_layers_per_cycle]]
    else:
        selected = [layer_idx for _, layer_idx in candidates]

    if log_rank0:
        if not selected:
            logger.info(
                "[EPLB] Abort async rearrange of %s: 0/%d layers qualified "
                "(imbalance %.4f -> %.4f, min_layer_gain=%.1f%%)",
                model_name,
                num_layers,
                cur_imb,
                prop_imb,
                100 * min_layer_gain,
            )
        elif cap_bypassed:
            logger.info(
                "[EPLB] Async rearrange %s: migrating %d/%d layers "
                "(imbalance %.4f -> %.4f, actual gain %.1f%%, "
                "bypassed max_layers=%d because cur_imb >= %.2f)",
                model_name,
                len(selected),
                num_layers,
                cur_imb,
                prop_imb,
                100 * actual_gain,
                max_layers_per_cycle,
                max_layers_bypass_imbalance,
            )
        elif len(selected) < num_layers:
            logger.info(
                "[EPLB] Async rearrange %s: migrating %d/%d layers "
                "(imbalance %.4f -> %.4f, actual gain %.1f%%, "
                "min_layer_gain=%.1f%%, max_layers=%d)",
                model_name,
                len(selected),
                num_layers,
                cur_imb,
                prop_imb,
                100 * actual_gain,
                100 * min_layer_gain,
                max_layers_per_cycle,
            )

    return selected, cap_bypassed


def _select_layers_to_migrate(
    old_physical_to_logical_map: torch.Tensor,
    new_physical_to_logical_map: torch.Tensor,
    logical_loads: torch.Tensor,
    ep_size: int,
    min_rearrange_gain: float,
    min_layer_gain: float,
    max_layers_per_cycle: int,
    model_name: str = "",
    log_rank0: bool = False,
    max_layers_bypass_imbalance: float = _MAX_LAYERS_BYPASS_IMBALANCE,
) -> list[int]:
    """Deterministically select MoE layers to migrate in this async EPLB cycle."""
    selected, _ = _select_layers_to_migrate_with_meta(
        old_physical_to_logical_map=old_physical_to_logical_map,
        new_physical_to_logical_map=new_physical_to_logical_map,
        logical_loads=logical_loads,
        ep_size=ep_size,
        min_rearrange_gain=min_rearrange_gain,
        min_layer_gain=min_layer_gain,
        max_layers_per_cycle=max_layers_per_cycle,
        model_name=model_name,
        log_rank0=log_rank0,
        max_layers_bypass_imbalance=max_layers_bypass_imbalance,
    )
    return selected


def _coordinate_worker_step(
    state: "EplbState",
    model_state: "EplbModelState",
    reset_epoch: int,
    policy_error: Exception | None,
    eplb_cpu_group: torch.distributed.ProcessGroup,
    ep_rank: int,
    layer_idx: int,
) -> bool:
    """All-reduce continue/error flags across EP ranks.

    Returns True if all ranks agree to proceed, False if the cycle must abort.
    """
    if (
        state.ft_reset_epoch != reset_epoch
        and eplb_cpu_group is not get_eplb_group().cpu_group
    ):
        return False
    if state.ft_reset_epoch == reset_epoch and layer_idx >= 0:
        model_state.worker_progress = 2 * layer_idx
    stopping = state.async_worker_stop.is_set()
    flag = torch.tensor(
        [
            int(
                model_state.rebalanced
                and state.ft_reset_epoch == reset_epoch
                and not stopping
                and policy_error is None
            ),
            int(policy_error is not None and not stopping),
        ],
        dtype=torch.int32,
        device="cpu",
    )
    torch.distributed.all_reduce(flag, group=eplb_cpu_group)
    if int(flag[1].item()):
        # Every rank cancels this rebalance; a failed rank restarts its
        # policy process for the next one.
        logger.error(
            "async worker (rank=%d): EPLB policy process failed on at "
            "least one rank; skipping this rebalance",
            ep_rank,
            exc_info=policy_error,
        )
        if policy_error is not None:
            _restart_policy_process(state)
        if state.ft_reset_epoch == reset_epoch:
            for cancelled_model in state.model_states.values():
                cancelled_model.rebalanced = False
        return False
    if int(flag[0].item()) != eplb_cpu_group.size():
        log = logger.debug if state.async_worker_stop.is_set() else logger.warning
        log(
            "async worker (rank=%d): layer %d coordinated stop "
            "(flag_sum=%d, group_size=%d)",
            ep_rank,
            layer_idx,
            int(flag[0].item()),
            eplb_cpu_group.size(),
        )
        if state.ft_reset_epoch == reset_epoch:
            for cancelled_model in state.model_states.values():
                cancelled_model.rebalanced = False
        return False
    return True


def _transfer_cycle(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool,
) -> None:
    """Run one rebalance pass over all model states and layers."""
    # Snapshot the FT reset epoch. A change in this value means a fault
    # recovery happened, and the in-flight rebalance must be abandoned.
    reset_epoch = state.ft_reset_epoch

    eplb_group = get_eplb_group().device_group
    eplb_cpu_group = get_eplb_group().cpu_group
    ep_rank = eplb_group.rank()
    ep_size = eplb_group.size()

    from .eplb_state import compute_logical_maps

    assert state.is_async
    for model_state in state.model_states.values():
        # Models rearrange() skipped stay unflagged on every rank.
        if not model_state.rebalanced:
            continue
        # Set the async worker's CUDA stream on the communicator
        communicator = model_state.communicator
        assert communicator is not None
        communicator.set_stream(stream)
        num_layers = model_state.model.num_moe_layers
        num_logical_experts = model_state.logical_to_physical_map.shape[1]

        t_start = time.perf_counter()
        physical_to_logical_map_cpu = None
        policy_error = None
        new_physical_to_logical_map = None
        if state.ft_reset_epoch == reset_epoch and not state.async_worker_stop.is_set():
            # Snapshot the physical_to_logical_map (synchronized with
            # rearrange_event) and copy it to CPU
            with device_stream(stream):
                physical_to_logical_map_cpu = model_state.physical_to_logical_map.cpu()
            try:
                new_physical_to_logical_map = run_rebalance_experts(
                    model_state, state, physical_to_logical_map_cpu, stream
                )
            except EplbPolicyProcessError as exc:
                policy_error = exc

        selected_layers: list[int] = []
        cap_bypassed = False
        if (
            policy_error is None
            and new_physical_to_logical_map is not None
            and physical_to_logical_map_cpu is not None
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
        ):
            if is_profile or model_state.eplb_stats is None:
                selected_layers = list(range(num_layers))
            else:
                selected_layers, cap_bypassed = _select_layers_to_migrate_with_meta(
                    old_physical_to_logical_map=physical_to_logical_map_cpu,
                    new_physical_to_logical_map=new_physical_to_logical_map,
                    logical_loads=model_state.eplb_stats.global_expert_load_window,
                    ep_size=ep_size,
                    min_rearrange_gain=state.parallel_config.eplb_config.min_rearrange_gain,
                    min_layer_gain=envs.VLLM_EPLB_ASYNC_MIN_LAYER_GAIN,
                    max_layers_per_cycle=envs.VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE,
                    model_name=model_state.model_name,
                    log_rank0=(ep_rank == 0),
                )
                if selected_layers and envs.VLLM_EPLB_GEMM_DIAG_INTERVAL > 0:
                    state._diag_collector.record_migration(
                        model_name=model_state.model_name,
                        old_physical_to_logical_map=physical_to_logical_map_cpu,
                        new_physical_to_logical_map=new_physical_to_logical_map,
                        logical_loads=model_state.eplb_stats.global_expert_load_window,
                        ep_size=ep_size,
                        selected_layers=selected_layers,
                        bypassed_max_layers=cap_bypassed,
                        dp_rank=ep_rank,
                        step=state._diag_step,
                    )

        if not selected_layers:
            # Always join peers in the coordinated-stop collective first so a
            # policy error or FT reset on any rank is handled without hanging.
            if not _coordinate_worker_step(
                state=state,
                model_state=model_state,
                reset_epoch=reset_epoch,
                policy_error=policy_error,
                eplb_cpu_group=eplb_cpu_group,
                ep_rank=ep_rank,
                layer_idx=-1,
            ):
                return
            # All ranks deterministically agreed to abort with 0 layer
            # transfers. Publish a no-op final sentinel so the main thread
            # clears `rebalanced` and resets `expert_rearrangement_step` in
            # strict lockstep across all EP ranks.
            if state.async_worker_stop.is_set():
                return
            if state.ft_reset_epoch == reset_epoch:
                consumed_event = CpuGpuEvent()
                model_state.pending_result = AsyncEplbLayerResult(
                    layer_idx=-1,
                    new_physical_to_logical_map=None,
                    transfer_metadata=None,
                    consumed_event=consumed_event,
                    is_last_layer=True,
                )
                if state.ft_reset_epoch != reset_epoch:
                    model_state.pending_result = None
                else:
                    while not consumed_event.wait(stream=stream, timeout=0.1):
                        if state.async_worker_stop.is_set():
                            return
                    assert model_state.pending_result is None
            continue

        migration_batches_by_layer = None
        if (
            policy_error is None
            and new_physical_to_logical_map is not None
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
            and state.parallel_config.eplb_config.migration_batching_enabled
        ):
            assert physical_to_logical_map_cpu is not None
            profile_name = "eplb: schedule migration batches"
            num_local_experts = model_state.model.expert_weights[0][0].shape[0]
            # The placement snapshots stay fixed for this rebalance cycle.
            # Precompute schedules once for all selected layers, then execute
            # transfers one layer at a time below to preserve the migration
            # lifecycle.
            selected_idx = torch.tensor(selected_layers, dtype=torch.long)
            with torch.profiler.record_function(profile_name):
                batches_list = schedule_migration_batches_for_layers(
                    num_local_experts,
                    physical_to_logical_map_cpu[selected_idx].numpy(),
                    new_physical_to_logical_map[selected_idx].numpy(),
                )
                migration_batches_by_layer = dict(zip(selected_layers, batches_list))

        # Execute one EPLB layer transfer per model forward pass. Each iteration
        # of this loop will copy the new set of expert weights into
        # model_state.expert_buffer, which will be consumed by the main thread in
        # move_to_workspace.
        # We sync the rebalanced flag across ranks before each iteration so
        # all ranks make a coordinated decision to continue or stop.
        num_selected = len(selected_layers)
        for migrate_pos, layer_idx in enumerate(selected_layers):
            if not _coordinate_worker_step(
                state=state,
                model_state=model_state,
                reset_epoch=reset_epoch,
                policy_error=policy_error,
                eplb_cpu_group=eplb_cpu_group,
                ep_rank=ep_rank,
                layer_idx=layer_idx,
            ):
                return

            assert physical_to_logical_map_cpu is not None
            assert new_physical_to_logical_map is not None
            new_layer_map = new_physical_to_logical_map[layer_idx]
            transfer_metadata = transfer_layer(
                old_layer_indices=physical_to_logical_map_cpu[layer_idx],
                new_layer_indices=new_layer_map,
                expert_weights=model_state.model.expert_weights[layer_idx],
                expert_weights_buffer=model_state.expert_buffer,
                communicator=communicator,
                ep_group=eplb_group,
                is_profile=is_profile,
                stream=stream,
                layer_idx=layer_idx,
                enable_migration_batching=(
                    state.parallel_config.eplb_config.migration_batching_enabled
                ),
                migration_batches=(
                    # This is only the current layer's schedule; it does not
                    # combine transfers from different layers.
                    migration_batches_by_layer[layer_idx]
                    if migration_batches_by_layer is not None
                    else None
                ),
            )

            # Offload logical map construction to the async worker thread while
            # device transfers are in flight on `stream`.
            new_logical_map, new_replica_count = compute_logical_maps(
                new_layer_map, num_logical_experts
            )

            # Wait until all writes to expert_buffer have finished before making the
            # AsyncEplbLayerResult visible to the main thread.
            if stream is not None:
                stream.synchronize()

            # Do not publish a stale transfer. The next layer's collective
            # coordinates cancellation with peers still finishing this layer.
            if state.async_worker_stop.is_set():
                return
            if state.ft_reset_epoch == reset_epoch:
                # This event guarantees that expert_buffer will not be overwritten by
                # subsequent iterations of this loop until the main thread has consumed
                # it. Record is called by the main thread after move_from_buffer().
                consumed_event = CpuGpuEvent()
                model_state.pending_result = AsyncEplbLayerResult(
                    layer_idx=layer_idx,
                    new_physical_to_logical_map=new_layer_map,
                    transfer_metadata=transfer_metadata,
                    consumed_event=consumed_event,
                    is_last_layer=(migrate_pos == num_selected - 1),
                    new_logical_to_physical_map=new_logical_map,
                    new_logical_replica_count=new_replica_count,
                )
                model_state.worker_progress = 2 * layer_idx + 1
                if state.ft_reset_epoch != reset_epoch:
                    model_state.pending_result = None
                else:
                    # Wait for the main thread to consume or discard the buffer.
                    while not consumed_event.wait(stream=stream, timeout=0.1):
                        if state.async_worker_stop.is_set():
                            return
                    # Host-issued writes (e.g. RDMA reads) are not stream-ordered.
                    if stream is not None:
                        stream.synchronize()
                    assert model_state.pending_result is None
        if (
            ep_rank == 0
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
        ):
            logger.info(
                "Async EPLB rearranged %d/%d layers of %s in %.2f s.",
                num_selected,
                num_layers,
                model_state.model_name,
                time.perf_counter() - t_start,
            )
