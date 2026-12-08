# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disk-cached startup strategy calibration for MLA DCP combine and query gather."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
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
from vllm.v1.attention.ops.dcp_combine_policy import (
    A2AVUpProjStrategy,
    AgRsVUpProjStrategy,
    DCPCombinePolicy,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.b12x_mla_bmm import (
        B12xMxfp8BmmWeight,
    )
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

DCP_POLICY_CACHE_SCHEMA_VERSION = 2
_DCP_PROBE_TOKENS = (1, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 192, 256)


def _dcp_policy_cache_dir() -> Path:
    try:
        from vllm.model_executor.warmup.flashinfer_autotune_cache import (
            flashinfer_autotune_root,
        )

        return flashinfer_autotune_root() / "pcie_ipc"
    except Exception:
        return Path(envs.VLLM_CACHE_ROOT) / "dcp_comm_calibration"


def _fi_pcie_ipc_caps(group: Any) -> tuple[dict[int, int], dict[int, int], Any]:
    dev_comm = getattr(group, "device_communicator", None)
    rs_caps: dict[int, int] = {}
    ag_caps: dict[int, int] = {}
    ws = None
    for attr, ws_attr, rows_attr, target in (
        ("fi_pcie_ipc_ar_comm", "rs_workspace", "rs_max_rows", rs_caps),
        ("fi_pcie_ipc_ag_comm", "workspace", "max_rows", ag_caps),
    ):
        comm = getattr(dev_comm, attr, None)
        if (
            comm is not None
            and getattr(comm, "disabled", True) is False
            and getattr(comm, ws_attr, None) is not None
        ):
            ws = ws or getattr(comm, ws_attr)
            raw = getattr(comm, rows_attr, None)
            if isinstance(raw, dict):
                target.update({int(k): int(v) for k, v in raw.items()})
    return rs_caps, ag_caps, ws


def _probe_tokens_for(max_tokens: int) -> tuple[int, ...]:
    cap = min(int(max_tokens), _DCP_PROBE_TOKENS[-1])
    if cap <= 0:
        return ()
    return tuple(sorted({*(t for t in _DCP_PROBE_TOKENS if t <= cap), cap}))


def _local_bmm_into(
    latent: torch.Tensor,
    w_local: torch.Tensor | B12xMxfp8BmmWeight,
    out: torch.Tensor,
    b: int,
    h_local: int,
    dim_v: int,
) -> None:
    from vllm.model_executor.layers.attention.b12x_mla_bmm import mla_bmm

    mla_bmm(
        latent.transpose(0, 1),
        w_local,
        out=out.view(b, h_local, dim_v).transpose(0, 1),
    )


def _format_timing_summary(timings_us: dict[str, dict[int, dict[str, Any]]]) -> str:
    parts: list[str] = []
    for curve_name, per_bucket in timings_us.items():
        buckets = []
        for b in sorted(per_bucket):
            row = per_bucket[b]
            metrics = ", ".join(
                f"{k}={v:.1f}us" for k, v in row.items() if k != "winner"
            )
            buckets.append(f"{b}: {{{metrics} -> {row['winner']}}}")
        parts.append(f"{curve_name}=[{', '.join(buckets)}]")
    return "; ".join(parts)


def _resolve_v_first_int8_ws(manager: Any, has_v_up_proj: bool) -> Any | None:
    from vllm.v1.attention.ops.dcp_v_first_int8_rs import (
        dcp_v_first_int8_rs_enabled,
        lookup_pcie_v_first_int8_rs_workspace,
    )

    if not has_v_up_proj or manager.use_a2a or not dcp_v_first_int8_rs_enabled():
        return None
    ws = getattr(manager, "v_first_int8_rs", None)
    if ws is None:
        h_local = manager.policy.total_heads // manager.group.world_size
        dim_v = manager.policy.v_head_dim or 0
        if h_local > 0 and dim_v > 0:
            ws = lookup_pcie_v_first_int8_rs_workspace(manager.group, h_local, dim_v)
    if ws is not None and getattr(ws, "_closed", False):
        return None
    return ws


def _benchmark_dcp_curves(
    manager: Any,
    probe_tokens: tuple[int, ...],
    *,
    has_v_up_proj: bool,
    has_b12x: bool,
    has_query_gather: bool,
    int8_rs_ws: Any | None,
    sample_w_uv_dcp: torch.Tensor | B12xMxfp8BmmWeight | None,
    timer: TimerFn,
) -> tuple[dict[str, Any], dict[str, dict[int, dict[str, Any]]], bool]:
    from vllm.model_executor.layers.attention.b12x_mla_bmm import (
        B12xMxfp8BmmWeight,
        mla_bmm,
        slice_mla_bmm_weight,
    )
    from vllm.v1.attention.ops.dcp import (
        _cp_lse_ag_rs_v_first,
        cp_lse_ag_out_rs,
        dcp_a2a_lse_reduce,
    )

    policy: DCPCombinePolicy = manager.policy
    group, dev = manager.group, manager.device
    rank, world_size = group.rank_in_group, group.world_size
    total_h, h_local = policy.total_heads, policy.total_heads // world_size
    dim_l, dim_v = policy.head_dim_l, policy.v_head_dim or 0
    is_base_e, b12x = manager.is_lse_base_on_e, manager.b12x_dcp_a2a
    max_b = probe_tokens[-1]

    po_buf = torch.zeros((max_b, total_h, dim_l), dtype=policy.output_dtype, device=dev)
    lse_buf = torch.zeros((max_b, total_h), dtype=torch.float32, device=dev)
    w_uv: torch.Tensor | B12xMxfp8BmmWeight | None = None
    w_local: torch.Tensor | B12xMxfp8BmmWeight | None = None
    out_buf = None
    if has_v_up_proj:
        reuse_w = (
            sample_w_uv_dcp is not None
            and tuple(sample_w_uv_dcp.shape) == (total_h, dim_l, dim_v)
            and sample_w_uv_dcp.device == dev
            and (
                isinstance(sample_w_uv_dcp, B12xMxfp8BmmWeight)
                or sample_w_uv_dcp.dtype == policy.output_dtype
            )
        )
        w_uv = (
            sample_w_uv_dcp
            if reuse_w
            else torch.zeros(
                (total_h, dim_l, dim_v), dtype=policy.output_dtype, device=dev
            )
        )
        assert w_uv is not None
        w_local = slice_mla_bmm_weight(w_uv, rank * h_local, (rank + 1) * h_local)
        out_buf = torch.empty(
            (max_b, h_local * dim_v), dtype=policy.output_dtype, device=dev
        )
    q_buf = (
        torch.zeros(
            (max_b, h_local, policy.query_head_dim),
            dtype=policy.query_dtype,
            device=dev,
        )
        if has_query_gather
        else None
    )

    ag_rs: list[tuple[int, AgRsVUpProjStrategy]] = []
    ag_rs_nb: list[tuple[int, AgRsVUpProjStrategy]] = []
    a2a: list[tuple[int, A2AVUpProjStrategy]] = []
    b12x_c: list[tuple[int, bool]] = []
    b12x_q: list[tuple[int, bool]] = []
    timings_us: dict[str, dict[int, dict[str, Any]]] = {}

    use_cudagraph = (
        timer is time_cuda_op and dev.type == "cuda" and torch.cuda.is_available()
    )
    dev_comm = getattr(group, "device_communicator", None)
    with ExitStack() as stack:
        capture_stream: torch.cuda.Stream | None = None
        if use_cudagraph:
            capture_stream = torch.cuda.Stream(device=dev)
            capture_stream.wait_stream(torch.cuda.current_stream(dev))
            # Enter the non-default capture stream OUTSIDE comm.capture() so
            # FlashInfer PCIe IPC workspaces rebind onto capture_stream cleanly.
            stack.enter_context(torch.cuda.stream(capture_stream))

        for attr in ("fi_pcie_ipc_ar_comm", "fi_pcie_ipc_ag_comm"):
            comm = getattr(dev_comm, attr, None)
            capture_fn = (
                getattr(comm, "capture", None)
                if comm is not None and not getattr(comm, "disabled", True)
                else None
            )
            if callable(capture_fn):
                stack.enter_context(capture_fn())

        def _measure(fn: Callable[[], Any]) -> float:
            if use_cudagraph:
                return time_cuda_op_cudagraph(fn, dev, capture_stream=capture_stream)
            return timer(fn, dev)

        for b in probe_tokens:
            po, lse = po_buf[:b], lse_buf[:b]
            b12x_ok = has_b12x and b12x is not None and b <= b12x.max_batch_size
            if has_v_up_proj and not manager.use_a2a:
                assert w_uv is not None and w_local is not None and out_buf is not None
                out = out_buf[:b]

                def _ag_rs_v(po=po, lse=lse, out=out, w=w_uv) -> None:
                    _cp_lse_ag_rs_v_first(
                        po,
                        lse,
                        w,
                        out,
                        group,
                        is_lse_base_on_e=is_base_e,
                        use_dbo_handoff=False,
                        use_int8_rs=False,
                    )

                def _ag_rs_l(po=po, lse=lse, out=out, b=b, wl=w_local) -> None:
                    lat = cp_lse_ag_out_rs(
                        po, lse, cp_group=group, is_lse_base_on_e=is_base_e
                    )
                    assert isinstance(lat, torch.Tensor)
                    _local_bmm_into(lat, wl, out, b, h_local, dim_v)

                t_v, t_l = _measure(_ag_rs_v), _measure(_ag_rs_l)
                nb_win: AgRsVUpProjStrategy = (
                    "ag_rs_v_first" if t_v <= t_l else "ag_rs_latent"
                )
                best_t = min(t_v, t_l)
                row_t: dict[str, Any] = {
                    "v_first": round(t_v, 1),
                    "latent": round(t_l, 1),
                }
                if int8_rs_ws is not None and 0 < b <= int8_rs_ws.max_tokens:

                    def _ag_rs_v_int8(po=po, lse=lse, out=out, w=w_uv) -> None:
                        _cp_lse_ag_rs_v_first(
                            po,
                            lse,
                            w,
                            out,
                            group,
                            is_lse_base_on_e=is_base_e,
                            use_dbo_handoff=False,
                            use_int8_rs=True,
                        )

                    t_vi8 = _measure(_ag_rs_v_int8)
                    row_t["v_first_int8"] = round(t_vi8, 1)
                    if t_vi8 <= best_t:
                        best_t = t_vi8
                        nb_win = "ag_rs_v_first_int8"
                ag_rs_nb.append((b, nb_win))
                best_s: AgRsVUpProjStrategy = nb_win
                if b12x_ok:
                    assert b12x is not None

                    def _ag_rs_b12x(
                        po: torch.Tensor = po,
                        lse: torch.Tensor = lse,
                        out: torch.Tensor = out,
                        b: int = b,
                        wl: torch.Tensor | B12xMxfp8BmmWeight = w_local,
                        ch: Any = b12x,
                    ) -> None:
                        _local_bmm_into(
                            ch.lse_reduce_scatter(po, lse, is_lse_base_on_e=is_base_e),
                            wl,
                            out,
                            b,
                            h_local,
                            dim_v,
                        )

                    t_b = _measure(_ag_rs_b12x)
                    row_t["b12x"] = round(t_b, 1)
                    if t_b <= best_t:
                        best_s = "b12x_latent"
                row_t["winner"] = best_s
                timings_us.setdefault("ag_rs_v_up_proj", {})[b] = row_t
                ag_rs.append((b, best_s))
            elif has_v_up_proj and manager.use_a2a:
                assert w_uv is not None and w_local is not None and out_buf is not None
                out = out_buf[:b]

                def _a2a_v(po=po, lse=lse, out=out, b=b, w=w_uv) -> None:
                    v = po.new_empty((b, total_h, dim_v))
                    mla_bmm(po.transpose(0, 1), w, out=v.transpose(0, 1))
                    dcp_a2a_lse_reduce(
                        v,
                        lse,
                        group,
                        is_lse_base_on_e=is_base_e,
                        out=out.view(b, h_local, dim_v),
                    )

                def _a2a_l(po=po, lse=lse, out=out, b=b, wl=w_local) -> None:
                    lat = dcp_a2a_lse_reduce(po, lse, group, is_lse_base_on_e=is_base_e)
                    assert isinstance(lat, torch.Tensor)
                    _local_bmm_into(lat, wl, out, b, h_local, dim_v)

                t_v, t_l = _measure(_a2a_v), _measure(_a2a_l)
                win_a2a: A2AVUpProjStrategy = (
                    "v_first" if t_v <= t_l else "latent_first"
                )
                timings_us.setdefault("a2a_v_up_proj", {})[b] = {
                    "v_first": round(t_v, 1),
                    "latent": round(t_l, 1),
                    "winner": win_a2a,
                }
                a2a.append((b, win_a2a))

            if b12x_ok:
                assert b12x is not None

                def _run_b12x_c(
                    po: torch.Tensor = po, lse: torch.Tensor = lse, ch: Any = b12x
                ) -> None:
                    ch.lse_reduce_scatter(po, lse, is_lse_base_on_e=is_base_e)

                def _run_grp_c(po: torch.Tensor = po, lse: torch.Tensor = lse) -> None:
                    if manager.use_a2a:
                        dcp_a2a_lse_reduce(po, lse, group, is_lse_base_on_e=is_base_e)
                    else:
                        cp_lse_ag_out_rs(
                            po, lse, cp_group=group, is_lse_base_on_e=is_base_e
                        )

                t_bc, t_gc = _measure(_run_b12x_c), _measure(_run_grp_c)
                win_bc = t_bc <= t_gc
                timings_us.setdefault("b12x_combine", {})[b] = {
                    "b12x": round(t_bc, 1),
                    "group": round(t_gc, 1),
                    "winner": "b12x" if win_bc else "group",
                }
                b12x_c.append((b, win_bc))
                if has_query_gather and q_buf is not None:
                    q = q_buf[:b]

                    def _run_b12x_q(q: torch.Tensor = q, ch: Any = b12x) -> None:
                        ch.all_gather_heads(q)

                    def _run_grp_q(q: torch.Tensor = q) -> None:
                        group.all_gather(q, dim=1)

                    t_bq, t_gq = _measure(_run_b12x_q), _measure(_run_grp_q)
                    win_bq = t_bq <= t_gq
                    timings_us.setdefault("b12x_query_gather", {})[b] = {
                        "b12x": round(t_bq, 1),
                        "group": round(t_gq, 1),
                        "winner": "b12x" if win_bq else "group",
                    }
                    b12x_q.append((b, win_bq))

    if use_cudagraph:
        torch.accelerator.synchronize(dev)
        torch.accelerator.empty_cache()

    payload: dict[str, Any] = {}
    if rank == 0:
        for name, rows in (
            ("ag_rs_v_up_proj", ag_rs),
            ("ag_rs_v_up_proj_no_b12x", ag_rs_nb),
            ("a2a_v_up_proj", a2a),
            ("b12x_combine", b12x_c),
            ("b12x_query_gather", b12x_q),
        ):
            if rows:
                payload[name] = StrategyCurve.from_items(rows).to_list()
    return payload, timings_us, use_cudagraph


def calibrate_dcp_combine_policy(
    manager: Any,
    *,
    capture_sizes: Sequence[int] | None = None,
    cache_dir: Path | None = None,
    sample_w_uv_dcp: torch.Tensor | B12xMxfp8BmmWeight | None = None,
    timer: TimerFn = time_cuda_op,
) -> DCPCombinePolicy:
    """Calibrate (or load cached) `DCPCombinePolicy` for `manager`'s geometry."""
    from vllm.model_executor.layers.attention.b12x_mla_bmm import (
        B12xMxfp8BmmWeight,
    )

    policy: DCPCombinePolicy = manager.policy
    group = manager.group
    world_size = group.world_size
    if world_size <= 1 or manager.use_pcp or manager.direct_a2a is not None:
        return policy

    has_v_up_proj = (
        manager.v_up_proj_combine is not None
        and manager.v_head_dim is not None
        and 0 < manager.v_head_dim < manager.output_head_dim
    )
    has_b12x = manager.b12x_dcp_a2a is not None
    has_query_gather = (
        has_b12x
        and not manager.dcp_q_replicate
        and manager.query_gather is not None
        and manager.direct_query_gather_max_tokens == 0
    )
    if not (has_v_up_proj or has_b12x):
        return policy

    max_tokens = manager.max_num_tokens
    if capture_sizes:
        pos = [int(s) for s in capture_sizes if int(s) > 0]
        if pos:
            max_tokens = min(max_tokens, max(pos))
    probe_tokens = _probe_tokens_for(max_tokens)
    if not probe_tokens:
        return policy

    int8_rs_ws = _resolve_v_first_int8_ws(manager, has_v_up_proj)
    if int8_rs_ws is not None:
        policy.has_v_first_int8 = True
        policy.v_first_int8_max_tokens = int(int8_rs_ws.max_tokens)

    ensure_rocm_mb = getattr(manager, "ensure_rocm_mailbox_workspaces", None)
    if callable(ensure_rocm_mb):
        ensure_rocm_mb()
    from vllm.v1.attention.ops.rocm_dcp_mailbox import (
        lookup_rocm_dcp_mailbox_workspace,
    )

    h_local = policy.total_heads // world_size
    rocm_mb_dim_l = (
        lookup_rocm_dcp_mailbox_workspace(group, h_local, policy.head_dim_l)
        if manager.use_a2a
        else None
    )
    rocm_mb_dim_v = (
        lookup_rocm_dcp_mailbox_workspace(group, h_local, policy.v_head_dim)
        if manager.use_a2a and policy.v_head_dim
        else None
    )

    rs_caps, ag_caps, fi_ws = _fi_pcie_ipc_caps(group)
    env_sig = build_env_signature(
        manager.device, world_size, getattr(group, "cpu_group", None), fi_ws
    )
    key_fields = {
        "schema_version": DCP_POLICY_CACHE_SCHEMA_VERSION,
        **env_sig,
        "backend_mode": "a2a" if manager.use_a2a else "ag_rs",
        "total_heads": policy.total_heads,
        "head_dim_l": policy.head_dim_l,
        "v_head_dim": policy.v_head_dim,
        **(
            {"kv_b_proj_mxfp8": True}
            if isinstance(sample_w_uv_dcp, B12xMxfp8BmmWeight)
            else {}
        ),
        "query_head_dim": policy.query_head_dim,
        "output_dtype": str(policy.output_dtype),
        "query_dtype": str(policy.query_dtype),
        "has_b12x": has_b12x,
        "b12x_max_batch_size": policy.b12x_max_batch_size,
        "has_v_up_proj": has_v_up_proj,
        "has_query_gather": has_query_gather,
        "fi_pcie_ipc_rs_caps": sorted(rs_caps.items()),
        "fi_pcie_ipc_ag_caps": sorted(ag_caps.items()),
        "overlap_lse_ag": bool(envs.VLLM_DCP_OVERLAP_LSE_AG),
        "v_first_int8_rs": int8_rs_ws is not None,
        "v_first_int8_rs_version": 3,
        "v_first_int8_rs_max_tokens": (
            int(int8_rs_ws.max_tokens) if int8_rs_ws is not None else 0
        ),
        "v_first_int8_rs_4plus4": (
            bool(int8_rs_ws.ordered_4plus4) if int8_rs_ws is not None else False
        ),
        "v_first_int8_rs_topology_mode": (
            int(getattr(int8_rs_ws, "topology_mode", 0))
            if int8_rs_ws is not None
            else -1
        ),
        **(
            {
                "rocm_dcp_mailbox_l": int(rocm_mb_dim_l.max_tokens)
                if rocm_mb_dim_l is not None
                else 0,
                "rocm_dcp_mailbox_v": int(rocm_mb_dim_v.max_tokens)
                if rocm_mb_dim_v is not None
                else 0,
            }
            if rocm_mb_dim_l is not None or rocm_mb_dim_v is not None
            else {}
        ),
        "probe_tokens": list(probe_tokens),
    }
    entry_id = make_cache_entry_id("dcp_combine", key_fields)
    ranks_attr = getattr(group, "ranks", None)
    ranks_tag = (
        "-".join(str(r) for r in ranks_attr)
        if isinstance(ranks_attr, (list, tuple))
        else f"ws{world_size}"
    )
    cache_file = (
        _dcp_policy_cache_dir() if cache_dir is None else cache_dir
    ) / f"dcp_combine_policy_{ranks_tag}.json"
    rank = group.rank_in_group
    bcast_group = getattr(group, "cpu_group", None) or group

    disk_entries: dict[str, Any] = load_json_cache(cache_file) if rank == 0 else {}
    cached: dict[str, Any] | None = None
    if rank == 0:
        entry = disk_entries.get(entry_id)
        if isinstance(entry, dict) and isinstance(entry.get("policy"), dict):
            cached = entry["policy"]
    cached = broadcast_from_group_rank0(
        cached, bcast_group, rank, world_size=world_size
    )
    if cached is not None and policy.apply_calibrated(cached):
        logger.info_once(
            "Loaded cached MLA DCP combine policy from %s: %s",
            str(cache_file),
            str(cached),
        )
        return policy

    payload, timings_us, used_cudagraph = _benchmark_dcp_curves(
        manager,
        probe_tokens,
        has_v_up_proj=has_v_up_proj,
        has_b12x=has_b12x,
        has_query_gather=has_query_gather,
        int8_rs_ws=int8_rs_ws,
        sample_w_uv_dcp=sample_w_uv_dcp,
        timer=timer,
    )
    payload = broadcast_from_group_rank0(
        payload, bcast_group, rank, world_size=world_size
    )
    policy.apply_calibrated(payload)

    if rank == 0 and payload:
        disk_entries[entry_id] = {
            "key": key_fields,
            "policy": payload,
            "timings_us": timings_us,
        }
        try:
            save_json_cache(cache_file, disk_entries)
        except OSError as exc:
            logger.warning("Failed to save DCP policy cache %s: %s", cache_file, exc)

    if rank == 0 and timings_us:
        logger.info(
            "Calibrated MLA DCP combine policy (cudagraph=%s, cache=%s): %s",
            used_cudagraph,
            str(cache_file),
            _format_timing_summary(timings_us),
        )
    else:
        logger.info_once(
            "Calibrated MLA DCP combine policy (cudagraph=%s, cache=%s): %s",
            used_cudagraph,
            str(cache_file),
            str(payload),
        )
    return policy


def warmup_dcp_combine_policy(worker: Worker) -> None:
    """Calibrate MLA DCP combine/query-gather policies once per unique geometry."""
    from vllm.platforms import current_platform

    if not current_platform.is_cuda() or not torch.cuda.is_available():
        return
    from vllm.model_executor.layers.attention.b12x_mla_bmm import (
        B12xMxfp8BmmWeight,
    )
    from vllm.v1.attention.ops.dcp import MLADCPManager
    runner = worker.model_runner
    models: list[torch.nn.Module] = [runner.model]
    draft = getattr(getattr(runner, "speculator", None), "model", None)
    if isinstance(draft, torch.nn.Module):
        models.append(draft)

    capture_sizes = getattr(
        worker.vllm_config.compilation_config, "cudagraph_capture_sizes", None
    )
    grouped: dict[
        tuple[Any, ...],
        tuple[list[MLADCPManager], torch.Tensor | B12xMxfp8BmmWeight | None],
    ] = {}
    for model in models:
        for module in model.modules():
            mgr = getattr(module, "dcp_manager", None)
            if (
                not isinstance(mgr, MLADCPManager)
                or mgr.group.world_size <= 1
                or mgr.use_pcp
                or mgr.direct_a2a is not None
                or mgr.device.type != "cuda"
            ):
                continue
            w_uv_dcp = getattr(module, "W_UV_dcp_mxfp8", None) or getattr(
                module, "W_UV_dcp", None
            )
            geom = (
                id(mgr.group),
                str(mgr.device),
                mgr.num_heads,
                mgr.output_head_dim,
                mgr.v_head_dim,
                mgr.query_head_dim,
                mgr.output_dtype,
                mgr.query_dtype,
                mgr.use_a2a,
                mgr.v_up_proj_combine is not None,
                getattr(mgr, "v_first_int8_rs", None) is not None,
                mgr.b12x_dcp_a2a is not None,
                mgr.dcp_q_replicate,
                mgr.is_lse_base_on_e,
                mgr.direct_query_gather_max_tokens,
                isinstance(w_uv_dcp, B12xMxfp8BmmWeight),
            )
            if geom not in grouped:
                grouped[geom] = ([mgr], w_uv_dcp)
            else:
                mgrs, cur_w = grouped[geom]
                mgrs.append(mgr)
                if cur_w is None and w_uv_dcp is not None:
                    grouped[geom] = (mgrs, w_uv_dcp)

    for mgrs, sample_w in grouped.values():
        calibrated = calibrate_dcp_combine_policy(
            mgrs[0], capture_sizes=capture_sizes, sample_w_uv_dcp=sample_w
        )
        payload = calibrated.to_cache_payload()
        if payload:
            for other in mgrs[1:]:
                other.policy.apply_calibrated(payload)
