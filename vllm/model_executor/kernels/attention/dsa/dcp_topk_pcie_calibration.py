# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disk-cached CUDA-Graph calibration for PCIe sharded DCP indexer top-k merge."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.device_communicators.pcie_ipc_envelope import (
    StrategyCurve,
    TimerFn,
    broadcast_from_group_rank0,
    build_env_signature,
    load_json_cache,
    make_cache_entry_id,
    save_json_cache,
    time_cuda_op,
    time_cuda_op_cudagraph,
)
from vllm.logger import init_logger
from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (
    PCIeShardedDCPTopKWorkspace,
    dcp_topk_pcie_sharded_enabled,
    iter_pcie_sharded_dcp_topk_workspaces,
)
from vllm.v1.attention.ops.dcp_comm_calibration import (
    _dcp_policy_cache_dir,
    _fi_pcie_ipc_caps,
    _probe_tokens_for,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)
DCP_TOPK_PCIE_CACHE_SCHEMA_VERSION = 2
_RunnerFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]


@dataclass(frozen=True, slots=True)
class DCPTopkMergeSpec:
    cp_interleave: int
    score_bits: int
    id_bits: int
    wire_score_bits: int = 0
    local_id_bits: int = 0
    owner_filtered: bool = False


def _parse_bool_curve(raw: Any) -> StrategyCurve[bool] | None:
    return StrategyCurve.from_list(raw, lambda v: isinstance(v, bool))


def _format_timings(timings_us: dict[int, dict[str, Any]]) -> str:
    return (
        "["
        + ", ".join(
            f"{b}: {{sharded={r['sharded']:.1f}us vs "
            f"replicated={r['replicated']:.1f}us -> {r['winner']}}}"
            for b, r in sorted(timings_us.items())
        )
        + "]"
    )


def _default_replicated_runner(
    ws: PCIeShardedDCPTopKWorkspace, max_b: int, spec: DCPTopkMergeSpec
) -> _RunnerFn:
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        pack_dcp_topk_candidates_compact_cutedsl,
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )

    dev, topk, w = ws.device, ws.topk, ws.world_size
    shape = (max_b, topk) if ws.compact else (max_b, topk, 2)
    packed_buf = torch.empty(
        shape, dtype=torch.int32 if ws.compact else torch.float32, device=dev
    )

    def _run(lb: torch.Tensor, ib: torch.Tensor, ob: torch.Tensor) -> None:
        b, p = ib.shape[0], packed_buf[: ib.shape[0]]
        if ws.compact:
            pack_dcp_topk_candidates_compact_cutedsl(
                lb, ib, p, spec.wire_score_bits, spec.local_id_bits, None
            )
            g = ws.group.all_gather(p.view(torch.bfloat16), dim=0)
            stable_topk_from_gathered_candidates_cutedsl(
                g.view(torch.int32).view(w, b, topk),
                topk,
                out=ob,
                score_bits=spec.wire_score_bits,
                id_bits=spec.id_bits,
                local_id_bits=spec.local_id_bits,
                cp_interleave=spec.cp_interleave,
            )
        else:
            pack_dcp_topk_candidates_cutedsl(
                lb, ib, p, ws.rank, w, spec.cp_interleave, None
            )
            g = ws.group.all_gather(p, dim=0)
            stable_topk_from_gathered_candidates_cutedsl(
                g.view(w, b, topk, 2),
                topk,
                out=ob,
                score_bits=spec.score_bits,
                id_bits=spec.id_bits,
            )

    return _run


def _benchmark_buckets(
    ws: PCIeShardedDCPTopKWorkspace,
    probe_tokens: tuple[int, ...],
    spec: DCPTopkMergeSpec,
    timer: TimerFn,
    replicated_runner: _RunnerFn | None,
) -> tuple[list[tuple[int, bool]], dict[int, dict[str, Any]], bool]:
    dev, topk, max_b = ws.device, ws.topk, probe_tokens[-1]
    logits_buf = torch.randn((max_b, topk), dtype=torch.float32, device=dev)
    topk_src = (
        torch.arange(topk, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .expand(max_b, topk)
        .contiguous()
    )
    out_buf = torch.empty((max_b, topk), dtype=torch.int32, device=dev)
    run_rep = replicated_runner or _default_replicated_runner(ws, max_b, spec)
    use_cg = timer is time_cuda_op and dev.type == "cuda" and torch.cuda.is_available()
    dev_comm = getattr(ws.group, "device_communicator", None)
    rows: list[tuple[int, bool]] = []
    timings_us: dict[int, dict[str, Any]] = {}

    with ExitStack() as stack:
        capture_stream: torch.cuda.Stream | None = None
        if use_cg:
            capture_stream = torch.cuda.Stream(device=dev)
            capture_stream.wait_stream(torch.cuda.current_stream(dev))
            stack.enter_context(torch.cuda.stream(capture_stream))
        for attr in ("fi_pcie_ipc_ar_comm", "fi_pcie_ipc_ag_comm"):
            comm = getattr(dev_comm, attr, None)
            if (
                comm is not None
                and not getattr(comm, "disabled", True)
                and callable(cap := getattr(comm, "capture", None))
            ):
                stack.enter_context(cap())

        def _measure(fn: Callable[[], Any]) -> float:
            if use_cg:
                return time_cuda_op_cudagraph(fn, dev, capture_stream=capture_stream)
            return timer(fn, dev)

        for b in probe_tokens:
            lb, ib, ob = logits_buf[:b], topk_src[:b], out_buf[:b]

            def _run_sharded(
                lb: torch.Tensor = lb,
                ib: torch.Tensor = ib,
                ob: torch.Tensor = ob,
            ) -> None:
                ws.merge(
                    lb,
                    ib,
                    spec.cp_interleave,
                    None,
                    spec.score_bits,
                    spec.id_bits,
                    wire_score_bits=spec.wire_score_bits,
                    local_id_bits=spec.local_id_bits,
                    out=ob,
                    owner_filtered=spec.owner_filtered,
                )

            def _run_rep(
                lb: torch.Tensor = lb,
                ib: torch.Tensor = ib,
                ob: torch.Tensor = ob,
            ) -> None:
                run_rep(lb, ib, ob)

            t_s = _measure(_run_sharded)
            t_r = _measure(_run_rep)
            win = t_s <= t_r
            rows.append((b, win))
            timings_us[b] = {
                "sharded": round(t_s, 1),
                "replicated": round(t_r, 1),
                "winner": "sharded" if win else "replicated",
            }

    if use_cg:
        torch.accelerator.synchronize(dev)
        torch.accelerator.empty_cache()
    return rows, timings_us, use_cg


def calibrate_dcp_topk_pcie_sharded(
    workspace: PCIeShardedDCPTopKWorkspace,
    spec: DCPTopkMergeSpec,
    *,
    capture_sizes: Sequence[int] | None = None,
    cache_dir: Path | None = None,
    timer: TimerFn = time_cuda_op,
    replicated_runner: _RunnerFn | None = None,
) -> StrategyCurve[bool] | None:
    """Calibrate (or load cached) sharded-IPC vs replicated-AG curve."""
    group, w, rank = workspace.group, workspace.world_size, workspace.rank
    max_rows = workspace.max_rows
    if capture_sizes and (pos := [int(s) for s in capture_sizes if int(s) > 0]):
        max_rows = min(max_rows, max(pos))
    probe_tokens = _probe_tokens_for(max_rows)
    if not probe_tokens:
        return None

    _, ag_caps, fi_ws = _fi_pcie_ipc_caps(group)
    env_sig = build_env_signature(
        workspace.device, w, getattr(group, "cpu_group", None), fi_ws
    )
    key_fields = {
        "schema_version": DCP_TOPK_PCIE_CACHE_SCHEMA_VERSION,
        **env_sig,
        "topk": workspace.topk,
        "compact": workspace.compact,
        "wire_score_bits": spec.wire_score_bits,
        "local_id_bits": spec.local_id_bits,
        "score_bits": spec.score_bits,
        "id_bits": spec.id_bits,
        "cp_interleave": spec.cp_interleave,
        "owner_filtered": spec.owner_filtered,
        "fi_pcie_ipc_ag_caps": sorted(ag_caps.items()),
        "probe_tokens": list(probe_tokens),
    }
    entry_id = make_cache_entry_id("dcp_topk_pcie_sharded", key_fields)
    ranks_attr = getattr(group, "ranks", None)
    ranks_tag = (
        "-".join(str(r) for r in ranks_attr)
        if isinstance(ranks_attr, (list, tuple))
        else f"ws{w}"
    )
    cache_file = (
        _dcp_policy_cache_dir() if cache_dir is None else cache_dir
    ) / f"dcp_topk_pcie_sharded_{ranks_tag}.json"
    bcast_group = getattr(group, "cpu_group", None) or group

    disk_entries: dict[str, Any] = load_json_cache(cache_file) if rank == 0 else {}
    cached_raw: list[list[Any]] | None = None
    if (
        rank == 0
        and isinstance((entry := disk_entries.get(entry_id)), dict)
        and _parse_bool_curve(entry.get("curve")) is not None
    ):
        cached_raw = entry["curve"]
    cached_raw = broadcast_from_group_rank0(cached_raw, bcast_group, rank, world_size=w)
    if cached_raw is not None and (curve := _parse_bool_curve(cached_raw)) is not None:
        workspace.set_policy_curve(curve)
        logger.info_once(
            "Loaded cached PCIe sharded DCP top-k curve from %s: %s",
            str(cache_file),
            str(cached_raw),
        )
        return curve

    rows, timings_us, used_cg = _benchmark_buckets(
        workspace, probe_tokens, spec, timer, replicated_runner
    )
    raw_curve = StrategyCurve.from_items(rows).to_list() if rank == 0 else None
    raw_curve = broadcast_from_group_rank0(raw_curve, bcast_group, rank, world_size=w)
    curve = _parse_bool_curve(raw_curve)
    workspace.set_policy_curve(curve)
    if rank == 0 and raw_curve is not None:
        disk_entries[entry_id] = {
            "key": key_fields,
            "curve": raw_curve,
            "timings_us": timings_us,
        }
        try:
            save_json_cache(cache_file, disk_entries)
        except OSError as exc:
            logger.warning("Failed to save DCP top-k cache %s: %s", cache_file, exc)
    if rank == 0 and timings_us:
        logger.info(
            "Calibrated PCIe sharded DCP top-k policy (cudagraph=%s, cache=%s): %s",
            used_cg,
            str(cache_file),
            _format_timings(timings_us),
        )
    return curve


def warmup_dcp_topk_pcie_sharded_policy(worker: Worker) -> None:
    """Calibrate PCIe sharded DCP top-k merge policy once per unique geometry."""
    from vllm.platforms import current_platform

    if (
        not current_platform.is_cuda()
        or not torch.cuda.is_available()
        or not dcp_topk_pcie_sharded_enabled()
    ):
        return
    from vllm.distributed import get_dcp_group
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        dcp_topk_score_bits,
    )
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
        dcp_topk_compact_wire_spec,
    )
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer

    kpool_cls = getattr(
        sys.modules.get("vllm.models.glm5next.nvidia.sparse_indexer"),
        "SparseAttnIndexerKpool",
        None,
    )
    runner = worker.model_runner
    models = [runner.model]
    draft = getattr(getattr(runner, "speculator", None), "model", None)
    if isinstance(draft, torch.nn.Module):
        models.append(draft)
    kpool_cfg = (
        getattr(worker.vllm_config.model_config.hf_text_config, "index_kpool", None)
        or 1
    )
    capture_sizes = getattr(
        worker.vllm_config.compilation_config, "cudagraph_capture_sizes", None
    )
    use_owner_filtered = (
        getattr(
            getattr(worker.vllm_config, "attention_config", None),
            "hisparse_config",
            None,
        )
        is None
    )
    seen: set[tuple[Any, ...]] = set()
    for mod in (m for model in models for m in model.modules()):
        if isinstance(mod, SparseAttnIndexer):
            if (
                mod.dcp_world_size <= 1
                or mod.use_pcp
                or mod.dcp_direct_topk_max_rows > 0
            ):
                continue
            select_k, num_pos = mod.topk_tokens, mod.max_model_len
            interleave = mod._parallel_config.cp_kv_cache_interleave_size
            owner_filtered = use_owner_filtered
        elif (
            kpool_cls is not None
            and isinstance(mod, kpool_cls)
            and mod.dcp_world_size > 1
        ):
            select_k = (
                mod.topk_tokens // kpool_cfg if kpool_cfg > 1 else mod.topk_tokens
            )
            num_pos = mod.max_pool_len
            raw_il = mod.cp_kv_cache_interleave_size
            interleave = raw_il // kpool_cfg if kpool_cfg > 1 else raw_il
            owner_filtered = False
        else:
            continue
        dcp_group = get_dcp_group()
        cspec = dcp_topk_compact_wire_spec(
            num_pos, mod.dcp_world_size, interleave, mod.logits_dtype
        )
        compact = cspec is not None
        spec = DCPTopkMergeSpec(
            cp_interleave=interleave,
            score_bits=dcp_topk_score_bits(mod.logits_dtype),
            id_bits=dcp_topk_id_bits(num_pos),
            wire_score_bits=cspec.wire_score_bits if cspec else 0,
            local_id_bits=cspec.local_id_bits if cspec else 0,
            owner_filtered=owner_filtered,
        )
        geom = (dcp_group.unique_name, select_k, compact, spec)
        if geom in seen:
            continue
        seen.add(geom)
        workspaces = iter_pcie_sharded_dcp_topk_workspaces(
            group_name=dcp_group.unique_name, topk=select_k, compact=compact
        )
        if not workspaces:
            continue
        curve = calibrate_dcp_topk_pcie_sharded(
            workspaces[0], spec, capture_sizes=capture_sizes
        )
        for other in workspaces[1:]:
            other.set_policy_curve(curve)
