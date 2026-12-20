# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardware SM partitioning via CUDA Green Contexts for comm/compute overlap.

Partitions a CUDA GPU's SMs into two strictly disjoint Green Contexts:
- ``comm_stream``: dedicated SMs for cooperative RDMA / collective kernels
  (e.g., ``flashinfer_rdma`` Dispatch/Combine on SM120).
- ``compute_stream``: remaining SMs for GEMM / MLA / MoE compute kernels.

Reuses ``flashinfer.green_ctx.split_device_green_ctx`` when available and
falls back to ``cuda.bindings.driver`` (``cuDevSmResourceSplitByCount`` +
``cuGreenCtxCreate`` + ``cuGreenCtxStreamCreate``). Fails open to ``None``
with a single clear warning when Green Contexts are disabled or unavailable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, cast

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# FlashInfer RDMA MoE AlltoAll legacy mode enforces
# ``ceil(num_experts / num_sms) < 15`` (i.e. <= 14 warp groups) and
# ``num_ctas > 1``.
FLASHINFER_RDMA_LEGACY_MAX_WARP_GROUPS = 14
DEFAULT_RDMA_GREEN_CTX_COMM_SMS = 32


@dataclass(frozen=True, slots=True)
class CommComputeGreenCtx:
    """Hardware-partitioned ``(comm_stream, compute_stream)`` Green Contexts."""

    device_index: int
    comm_stream: torch.cuda.Stream
    compute_stream: torch.cuda.Stream
    comm_sms: int
    compute_sms: int
    total_sms: int
    backend: str
    # Retain opaque driver / resource handles for process lifetime.
    _handles: tuple[Any, ...] = field(default=(), repr=False)
    # Per-partition disjoint comm streams and SM counts. Standard 2-way splits
    # leave these empty (properties return 1-tuples); N+1-way disjoint splits
    # (e.g. 16 disp + 16 comb + 156 compute on SM120) populate all N streams.
    comm_streams: tuple[torch.cuda.Stream, ...] = ()
    comm_group_sms: tuple[int, ...] = ()

    @property
    def lost_sms(self) -> int:
        """SMs unaccounted for after hardware alignment (0 when lossless)."""
        return self.total_sms - (self.comm_sms + self.compute_sms)

    @property
    def stream_pair(self) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        """Return ``(comm_stream, compute_stream)`` for DBO / 2-wave decode."""
        return (self.comm_stream, self.compute_stream)

    @property
    def disjoint_comm_streams(self) -> tuple[torch.cuda.Stream, ...]:
        """Hardware-disjoint comm streams (1-tuple for 2-way, N-tuple for N+1-way)."""
        return self.comm_streams if self.comm_streams else (self.comm_stream,)

    @property
    def disjoint_comm_sms(self) -> tuple[int, ...]:
        """Per-partition SM counts matching ``disjoint_comm_streams``."""
        return self.comm_group_sms if self.comm_group_sms else (self.comm_sms,)

    @property
    def has_disjoint_comm_ctxs(self) -> bool:
        """Whether comm SMs are split across >=2 disjoint hardware Green Contexts."""
        return len(self.disjoint_comm_streams) >= 2

_COMM_COMPUTE_GREEN_CTXS: dict[int, CommComputeGreenCtx] = {}
_COMPUTE_AUX_STREAMS: dict[int, tuple[torch.cuda.Stream, Any]] = {}
_COMM_AUX_STREAMS: dict[tuple[int, int, int], tuple[torch.cuda.Stream, Any]] = {}
_COMM_ONLY_GREEN_STREAMS: dict[
    tuple[int, int, int], tuple[torch.cuda.Stream, int, tuple[Any, ...]]
] = {}


def get_sm_count_constraint(major: int, minor: int) -> tuple[int, int]:
    """Return ``(min_sm_count, sm_alignment)`` for a CUDA compute capability."""
    if major == 6:
        return (1, 1)
    if major == 7:
        return (2, 2)
    if major == 8:
        return (4, 2)
    if major >= 9:
        return (8, 8)
    raise ValueError(f"Unsupported CUDA capability for Green Contexts: {major}.{minor}")


def min_comm_sms_for_rdma_legacy(num_experts: int) -> int:
    """Minimum SMs satisfying FlashInfer RDMA legacy ``ceil(E / sms) < 15``."""
    if num_experts <= 0:
        return 0
    return max(2, math.ceil(num_experts / FLASHINFER_RDMA_LEGACY_MAX_WARP_GROUPS))


def align_comm_green_ctx_sms(
    requested_sms: int,
    total_sms: int,
    major: int,
    minor: int,
    *,
    num_experts: int | None = None,
    rdma_legacy_mode: bool = False,
) -> tuple[int, int]:
    """Compute aligned ``(comm_sms, compute_sms)`` for a disjoint GPU split.

    Honors architecture SM partition alignment (``8`` on SM90+/SM120),
    FlashInfer RDMA legacy ``ceil(num_experts / comm_sms) < 15`` when enabled,
    and requires leaving at least ``min_sm_count`` SMs for compute.
    """
    if requested_sms <= 0:
        raise ValueError(f"comm_sms must be positive, got {requested_sms}")
    if total_sms <= 0:
        raise ValueError(f"total_sms must be positive, got {total_sms}")

    min_sm_count, sm_alignment = get_sm_count_constraint(major, minor)
    effective = requested_sms
    if rdma_legacy_mode and num_experts is not None and num_experts > 0:
        effective = max(effective, min_comm_sms_for_rdma_legacy(num_experts))

    base = max(effective, min_sm_count)
    comm_sms = ((base + sm_alignment - 1) // sm_alignment) * sm_alignment
    compute_sms = total_sms - comm_sms
    if compute_sms < min_sm_count:
        raise ValueError(
            f"Cannot partition {total_sms} SMs on SM{major}{minor} into "
            f"comm={comm_sms} SMs (requested={requested_sms}, "
            f"alignment={sm_alignment}, min_partition={min_sm_count}): "
            f"only {compute_sms} SMs left for compute."
        )
    return (comm_sms, compute_sms)


def align_disjoint_comm_green_ctx_sms(
    requested_group_sms: tuple[int, ...],
    total_sms: int,
    major: int,
    minor: int,
    *,
    num_experts: int | None = None,
    rdma_legacy_mode: bool = False,
) -> tuple[tuple[int, ...], int]:
    """Compute hardware-aligned ``(group_sms_tuple, compute_sms)`` for a
    disjoint multi-comm + compute GPU SM partition (e.g. ``((16, 16), 156)`` on
    188-SM SM120).

    Honors architecture SM partition alignment (``8`` on SM90+/SM120),
    FlashInfer RDMA legacy ``ceil(num_experts / sms) < 15`` when enabled,
    and requires leaving at least ``min_sm_count`` SMs for compute.
    """
    if not requested_group_sms:
        raise ValueError("requested_group_sms must be non-empty")
    if total_sms <= 0:
        raise ValueError(f"total_sms must be positive, got {total_sms}")

    min_sm_count, sm_alignment = get_sm_count_constraint(major, minor)
    legacy_floor = (
        min_comm_sms_for_rdma_legacy(num_experts)
        if rdma_legacy_mode and num_experts is not None and num_experts > 0
        else 0
    )

    aligned_groups: list[int] = []
    for idx, req in enumerate(requested_group_sms):
        if req <= 0:
            raise ValueError(
                f"comm_group_sms[{idx}] must be positive, got {req}"
            )
        effective = max(req, legacy_floor, min_sm_count)
        aligned = ((effective + sm_alignment - 1) // sm_alignment) * sm_alignment
        aligned_groups.append(aligned)

    total_comm = sum(aligned_groups)
    compute_sms = total_sms - total_comm
    if compute_sms < min_sm_count:
        raise ValueError(
            f"Cannot partition {total_sms} SMs on SM{major}{minor} into "
            f"disjoint comm={tuple(aligned_groups)} (sum={total_comm} SMs, "
            f"requested={requested_group_sms}, alignment={sm_alignment}, "
            f"min_partition={min_sm_count}): only {compute_sms} SMs left "
            f"for compute."
        )
    return (tuple(aligned_groups), compute_sms)


def plan_disjoint_comm_group_sms(
    total_comm_sms: int,
    *,
    disp_sms: int | None = None,
    comb_sms: int | None = None,
    major: int = 12,
    minor: int = 0,
) -> tuple[int, int] | None:
    """Plan two hardware-aligned disjoint ``(disp_ctx_sms, comb_ctx_sms)``
    partitions within a ``total_comm_sms`` comm budget.

    Returns ``None`` if ``total_comm_sms`` cannot accommodate two valid
    hardware-aligned partitions (e.g. ``8`` SMs on SM120 where ``min=8``),
    allowing callers to fail open cleanly to a single shared comm GreenCtx.
    """
    if total_comm_sms <= 0:
        return None
    min_sm_count, sm_alignment = get_sm_count_constraint(major, minor)

    def _ceil_align(val: int) -> int:
        base = max(val, min_sm_count)
        return ((base + sm_alignment - 1) // sm_alignment) * sm_alignment

    aligned_total = _ceil_align(total_comm_sms)
    if aligned_total < 2 * min_sm_count:
        return None

    if disp_sms is None and comb_sms is None:
        half = aligned_total // 2
        if half >= min_sm_count and half % sm_alignment == 0:
            return (half, half)
        # Odd multiple of sm_alignment (e.g. 24 = 8 + 16 on SM120): give the
        # larger aligned share to Combine (C0/C1 is heavier than D1/D2).
        c_grp = _ceil_align(half)
        d_grp = aligned_total - c_grp
        if d_grp < min_sm_count:
            return None
        return (d_grp, c_grp)

    if disp_sms is not None and comb_sms is None:
        if disp_sms <= 0:
            return None
        d_grp = _ceil_align(disp_sms)
        c_grp = aligned_total - d_grp
        if c_grp < min_sm_count:
            return None
        return (d_grp, c_grp)

    if disp_sms is None and comb_sms is not None:
        if comb_sms <= 0:
            return None
        c_grp = _ceil_align(comb_sms)
        d_grp = aligned_total - c_grp
        if d_grp < min_sm_count:
            return None
        return (d_grp, c_grp)

    assert disp_sms is not None and comb_sms is not None
    if disp_sms <= 0 or comb_sms <= 0:
        return None
    d_grp = _ceil_align(disp_sms)
    c_grp = _ceil_align(comb_sms)
    if d_grp + c_grp <= aligned_total:
        return (d_grp, c_grp)
    # Ceil-aligning both sides overflowed `aligned_total` (e.g. disp=12, comb=20
    # within 32 SMs on SM120 where alignment=8 yields ceil 16+24=40 > 32).
    # Preserve the caller's asymmetry direction rather than blindly clamping
    # combine down to symmetric (16, 16).
    max_single = aligned_total - min_sm_count
    if comb_sms > disp_sms:
        c_prior = min(c_grp, max_single)
        d_prior = aligned_total - c_prior
        if d_prior >= min_sm_count:
            return (d_prior, c_prior)
    elif disp_sms > comb_sms:
        d_prior = min(d_grp, max_single)
        c_prior = aligned_total - d_prior
        if c_prior >= min_sm_count:
            return (d_prior, c_prior)
    else:
        half = aligned_total // 2
        if half >= min_sm_count and half % sm_alignment == 0:
            return (half, half)
        c_prior = min(_ceil_align(half), max_single)
        d_prior = aligned_total - c_prior
        if d_prior >= min_sm_count:
            return (d_prior, c_prior)
    return None


def resolve_disjoint_comm_group_sms(
    total_comm_sms: int,
    *,
    disp_sms: int | None = None,
    comb_sms: int | None = None,
    device: torch.device | int | None = None,
) -> tuple[int, int] | None:
    """Resolve hardware-aligned ``(disp_ctx_sms, comb_ctx_sms)`` for ``device``."""
    if not current_platform.is_cuda() or not torch.cuda.is_available():
        return None
    try:
        device_index = _normalize_device_index(device)
        props = torch.cuda.get_device_properties(torch.device("cuda", device_index))
        return plan_disjoint_comm_group_sms(
            total_comm_sms,
            disp_sms=disp_sms,
            comb_sms=comb_sms,
            major=int(props.major),
            minor=int(props.minor),
        )
    except Exception:  # noqa: BLE001 - fail open to single shared comm GreenCtx
        return None


def should_enforce_rdma_legacy_floor() -> bool:
    """Whether Green Context creation should bump ``comm_sms`` up to FlashInfer
    RDMA legacy's ``ceil(num_experts / comm_sms) < 15`` floor.

    Enforced when ``VLLM_FLASHINFER_RDMA_COMM_MODE="legacy"`` or when
    ``"auto"`` uses the default SM budget. When the user explicitly sets
    ``VLLM_COMM_GREEN_CTX_SMS`` under ``"auto"`` or ``"coalesced"``, compact
    partitions (e.g. 16-24 SMs) are honored directly and ``all2all.py``
    resolves ``"auto"`` to ``"coalesced"`` whenever ``ceil(E / sms) >= 15``.
    """
    comm_mode = envs.VLLM_FLASHINFER_RDMA_COMM_MODE
    if comm_mode == "coalesced":
        return False
    if comm_mode == "legacy":
        return True
    return envs.VLLM_COMM_GREEN_CTX_SMS is None


def resolve_requested_comm_sms(
    *,
    comm_sms: int | float | None = None,
    all2all_backend: str | None = None,
    total_sms: int | None = None,
) -> int | None:
    """Resolve the requested comm SM count from args and env vars.

    Accepts either an explicit positive integer SM count (e.g. 16, 24, 32, 48,
    64, 80) or a fractional share of ``total_sms`` in ``(0, 1)`` (e.g. 0.15,
    0.25). Returns ``None`` when explicitly disabled (``<= 0``).
    """
    raw: int | float | None = (
        comm_sms if comm_sms is not None else envs.VLLM_COMM_GREEN_CTX_SMS
    )
    if raw is not None:
        if isinstance(raw, bool):
            raise ValueError(f"comm_sms must be int or float, got {raw!r}")
        if isinstance(raw, float):
            if not math.isfinite(raw):
                raise ValueError(f"comm_sms must be finite, got {raw!r}")
            if raw <= 0.0:
                return None
            if raw >= 1.0:
                raise ValueError(
                    "Fractional comm_sms must be in (0, 1); use an integer "
                    f"for an explicit SM count, got {raw!r}."
                )
            if total_sms is None or total_sms <= 0:
                raise ValueError(
                    "total_sms must be provided and positive when resolving "
                    f"fractional comm_sms={raw!r}."
                )
            return max(1, round(total_sms * raw))
        return raw if raw > 0 else None

    dbo_comm_sms = envs.VLLM_DBO_COMM_SMS
    if all2all_backend == "flashinfer_rdma":
        if dbo_comm_sms > 0:
            return max(dbo_comm_sms, DEFAULT_RDMA_GREEN_CTX_COMM_SMS)
        return DEFAULT_RDMA_GREEN_CTX_COMM_SMS
    return dbo_comm_sms if dbo_comm_sms > 0 else None


def _normalize_device_index(device: torch.device | int | None) -> int:
    if isinstance(device, int):
        return device
    if isinstance(device, torch.device) and device.index is not None:
        return device.index
    return torch.accelerator.current_device_index()


def _enable_flashinfer_cake_sm_partitions() -> None:
    try:
        from flashinfer.cake_fmha import enable_cake_fmha_sm_partitions

        enable_cake_fmha_sm_partitions(True)
    except Exception:  # noqa: BLE001 - optional FlashInfer integration
        pass


def _check_driver_result(result: tuple[Any, ...], op_name: str) -> Any:
    err = result[0]
    if int(err) != 0:
        raise RuntimeError(f"{op_name} failed with CUDA driver error {err!r}")
    if len(result) == 2:
        return result[1]
    return result[1:]


def _split_multi_via_flashinfer(
    dev: torch.device,
    num_groups: int,
    group_sms: int,
) -> tuple[
    tuple[torch.cuda.Stream, ...],
    torch.cuda.Stream,
    tuple[int, ...],
    int,
    tuple[Any, ...],
]:
    from flashinfer.green_ctx import split_device_green_ctx

    with torch.accelerator.device_index(dev.index):
        streams, resources = split_device_green_ctx(dev, num_groups, group_sms)
    expected = num_groups + 1
    if len(streams) != expected or len(resources) != expected:
        raise RuntimeError(
            f"Expected {expected} Green Context partitions from flashinfer, "
            f"got {len(streams)} streams and {len(resources)} resources"
        )
    actual_comm = tuple(int(r.sm.smCount) for r in resources[:num_groups])
    actual_compute = int(resources[num_groups].sm.smCount)
    return (
        tuple(cast(torch.cuda.Stream, s) for s in streams[:num_groups]),
        cast(torch.cuda.Stream, streams[num_groups]),
        actual_comm,
        actual_compute,
        tuple(resources),
    )


def _split_via_flashinfer(
    dev: torch.device,
    comm_sms: int,
) -> tuple[torch.cuda.Stream, torch.cuda.Stream, int, int, tuple[Any, ...]]:
    comm_streams, compute_stream, actual_comm, actual_compute, resources = (
        _split_multi_via_flashinfer(dev, 1, comm_sms)
    )
    return (
        comm_streams[0],
        compute_stream,
        actual_comm[0],
        actual_compute,
        resources,
    )


def _split_multi_via_cuda_driver(
    dev: torch.device,
    comm_group_sms: tuple[int, ...],
    comm_priority: int,
    *,
    min_sm_count: int = 1,
    sm_alignment: int = 1,
) -> tuple[
    tuple[torch.cuda.Stream, ...],
    torch.cuda.Stream,
    tuple[int, ...],
    int,
    int,
    tuple[Any, ...],
]:
    """Partition root SM resource into ``len(comm_group_sms)`` strictly
    disjoint comm Green Contexts plus one disjoint remaining compute Green
    Context.

    For equal comm group sizes (e.g. ``(16, 16)`` on 188-SM SM120 ->
    ``16 + 16 + 156``), executes a SINGLE atomic
    ``cuDevSmResourceSplitByCount(nbGroups=N, input=root, 0, minCount=S)``
    call on the root device SM resource. For asymmetric group sizes (e.g.
    ``(8, 16)``), splits sequentially from ``remaining`` with a driver-safe
    ``cuGreenCtxGetDevResource`` refresh fallback if needed.
    """
    import cuda.bindings.driver as driver

    if not comm_group_sms:
        raise ValueError("comm_group_sms must be non-empty")

    cu_dev = _check_driver_result(driver.cuDeviceGet(dev.index), "cuDeviceGet")
    sm_resource = _check_driver_result(
        driver.cuDeviceGetDevResource(
            cu_dev, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        ),
        "cuDeviceGetDevResource",
    )
    hw_total_sms = int(sm_resource.sm.smCount)

    comm_resources: list[Any] = []
    temp_green_ctxs: list[Any] = []
    green_ctxs: list[Any] = []
    raw_streams: list[Any] = []
    compute_res: Any = None

    def _create_ctx_and_stream(desc: Any, priority: int) -> None:
        green_ctx = _check_driver_result(
            driver.cuGreenCtxCreate(
                desc,
                cu_dev,
                driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
            ),
            "cuGreenCtxCreate",
        )
        green_ctxs.append(green_ctx)
        raw_stream = _check_driver_result(
            driver.cuGreenCtxStreamCreate(
                green_ctx,
                driver.CUstream_flags.CU_STREAM_NON_BLOCKING,
                priority,
            ),
            "cuGreenCtxStreamCreate",
        )
        raw_streams.append(raw_stream)

    try:
        if len(set(comm_group_sms)) == 1:
            nb_groups = len(comm_group_sms)
            min_count = comm_group_sms[0]
            groups, num_groups, remaining = _check_driver_result(
                driver.cuDevSmResourceSplitByCount(
                    nb_groups, sm_resource, 0, min_count
                ),
                "cuDevSmResourceSplitByCount",
            )
            if int(num_groups) != nb_groups or len(groups) != nb_groups:
                raise RuntimeError(
                    f"cuDevSmResourceSplitByCount produced {num_groups} groups, "
                    f"expected {nb_groups}"
                )
            comm_resources = list(groups)
            compute_res = remaining
        else:
            cur_res = sm_resource
            for idx, group_sms in enumerate(comm_group_sms):
                try:
                    groups, num_groups, remaining = _check_driver_result(
                        driver.cuDevSmResourceSplitByCount(1, cur_res, 0, group_sms),
                        f"cuDevSmResourceSplitByCount(group_{idx})",
                    )
                except Exception as exc:
                    if idx == 0 or not _is_resource_config_error(exc):
                        raise
                    tmp_desc = _check_driver_result(
                        driver.cuDevResourceGenerateDesc([cur_res], 1),
                        f"cuDevResourceGenerateDesc(refresh_{idx})",
                    )
                    tmp_gctx = _check_driver_result(
                        driver.cuGreenCtxCreate(
                            tmp_desc,
                            cu_dev,
                            driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
                        ),
                        f"cuGreenCtxCreate(refresh_{idx})",
                    )
                    temp_green_ctxs.append(tmp_gctx)
                    cur_res = _check_driver_result(
                        driver.cuGreenCtxGetDevResource(
                            tmp_gctx,
                            driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM,
                        ),
                        f"cuGreenCtxGetDevResource(refresh_{idx})",
                    )
                    groups, num_groups, remaining = _check_driver_result(
                        driver.cuDevSmResourceSplitByCount(1, cur_res, 0, group_sms),
                        f"cuDevSmResourceSplitByCount(refreshed_group_{idx})",
                    )
                if int(num_groups) != 1 or len(groups) != 1:
                    raise RuntimeError(
                        f"cuDevSmResourceSplitByCount(group_{idx}) produced "
                        f"{num_groups} groups, expected 1"
                    )
                comm_resources.append(groups[0])
                cur_res = remaining
            compute_res = cur_res

        actual_comm_groups = tuple(int(res.sm.smCount) for res in comm_resources)
        actual_compute = int(compute_res.sm.smCount)
        if any(s <= 0 for s in actual_comm_groups) or actual_compute <= 0:
            raise RuntimeError(
                f"cuDevSmResourceSplitByCount returned non-positive SM partition "
                f"(comm={actual_comm_groups}, compute={actual_compute}, "
                f"total={hw_total_sms})"
            )

        for idx, comm_res in enumerate(comm_resources):
            comm_desc = _check_driver_result(
                driver.cuDevResourceGenerateDesc([comm_res], 1),
                "cuDevResourceGenerateDesc(comm)"
                if len(comm_resources) == 1
                else f"cuDevResourceGenerateDesc(comm_{idx})",
            )
            _create_ctx_and_stream(comm_desc, comm_priority)

        try:
            compute_desc = _check_driver_result(
                driver.cuDevResourceGenerateDesc([compute_res], 1),
                "cuDevResourceGenerateDesc(remaining)",
            )
        except Exception as exc:
            aligned_rem = (actual_compute // sm_alignment) * sm_alignment
            logger.warning_once(
                "cuDevResourceGenerateDesc failed for remaining compute "
                "partition (%d SMs) on cuda:%d (%s); retrying with aligned "
                "%d-SM sub-partition.",
                actual_compute,
                dev.index,
                exc,
                aligned_rem,
            )
            if aligned_rem < min_sm_count or aligned_rem == actual_compute:
                raise
            rem_groups, rem_num_groups, _ = _check_driver_result(
                driver.cuDevSmResourceSplitByCount(1, compute_res, 0, aligned_rem),
                "cuDevSmResourceSplitByCount(remaining)",
            )
            if int(rem_num_groups) != 1 or len(rem_groups) != 1:
                raise RuntimeError(
                    f"cuDevSmResourceSplitByCount(remaining) produced "
                    f"{rem_num_groups} groups, expected 1"
                ) from exc
            compute_res = rem_groups[0]
            actual_compute = int(compute_res.sm.smCount)
            compute_desc = _check_driver_result(
                driver.cuDevResourceGenerateDesc([compute_res], 1),
                "cuDevResourceGenerateDesc(aligned_remaining)",
            )
        _create_ctx_and_stream(compute_desc, 0)
    except Exception:
        for raw_stream in reversed(raw_streams):
            driver.cuStreamDestroy(raw_stream)
        for green_ctx in reversed(green_ctxs):
            driver.cuGreenCtxDestroy(green_ctx)
        raise
    finally:
        for tmp_gctx in reversed(temp_green_ctxs):
            try:
                driver.cuGreenCtxDestroy(tmp_gctx)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

    _enable_flashinfer_cake_sm_partitions()
    comm_streams = tuple(
        cast(torch.cuda.Stream, torch.cuda.ExternalStream(int(raw_s), device=dev))
        for raw_s in raw_streams[:-1]
    )
    compute_stream = cast(
        torch.cuda.Stream, torch.cuda.ExternalStream(int(raw_streams[-1]), device=dev)
    )
    return (
        comm_streams,
        compute_stream,
        actual_comm_groups,
        actual_compute,
        hw_total_sms,
        (*green_ctxs, *raw_streams),
    )


def _split_via_cuda_driver(
    dev: torch.device,
    comm_sms: int,
    comm_priority: int,
    *,
    min_sm_count: int = 1,
    sm_alignment: int = 1,
) -> tuple[torch.cuda.Stream, torch.cuda.Stream, int, int, int, tuple[Any, ...]]:
    (
        comm_streams,
        compute_stream,
        actual_comm_groups,
        actual_compute,
        hw_total_sms,
        handles,
    ) = _split_multi_via_cuda_driver(
        dev,
        (comm_sms,),
        comm_priority,
        min_sm_count=min_sm_count,
        sm_alignment=sm_alignment,
    )
    return (
        comm_streams[0],
        compute_stream,
        actual_comm_groups[0],
        actual_compute,
        hw_total_sms,
        handles,
    )


def _is_resource_config_error(exc: Exception) -> bool:
    msg = str(exc)
    return any(
        token in msg
        for token in (
            "cuDevResourceGenerateDesc",
            "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION",
            "code=915",
            "error 915",
        )
    )


def maybe_create_comm_compute_green_ctx(
    device: torch.device | int | None = None,
    *,
    comm_sms: int | float | None = None,
    comm_group_sms: tuple[int, ...] | list[int] | None = None,
    all2all_backend: str | None = None,
    num_experts: int | None = None,
    rdma_legacy_mode: bool = False,
    comm_priority: int = -1,
    force_enable: bool = False,
) -> CommComputeGreenCtx | None:
    """Create or retrieve cached disjoint ``(comm, compute)`` Green Contexts.

    When ``comm_group_sms`` specifies ``>= 2`` partitions (e.g. ``(16, 16)`` on
    188-SM SM120), splits the device into strictly disjoint comm Green Contexts
    plus one disjoint remaining compute Green Context (e.g. ``16 + 16 + 156``).

    Returns ``None`` (failing open to standard CUDA streams) if opt-in
    ``VLLM_DBO_GREEN_CTX`` is disabled or Green Context creation fails.
    """
    if not force_enable and not envs.VLLM_DBO_GREEN_CTX:
        return None

    if not current_platform.is_cuda() or not torch.cuda.is_available():
        logger.warning_once(
            "VLLM_DBO_GREEN_CTX is enabled, but CUDA is unavailable; "
            "falling back to standard streams."
        )
        return None

    req_groups: tuple[int, ...] | None = (
        tuple(int(x) for x in comm_group_sms)
        if comm_group_sms is not None and len(comm_group_sms) > 0
        else None
    )
    multi_comm = req_groups is not None and len(req_groups) >= 2

    device_index = _normalize_device_index(device)
    cached = _COMM_COMPUTE_GREEN_CTXS.get(device_index)
    if cached is not None:
        if multi_comm and not cached.has_disjoint_comm_ctxs:
            logger.warning_once(
                "Cached comm Green Context on cuda:%d uses a single shared "
                "%d-SM partition rather than %d disjoint comm partitions "
                "(requested=%s); reusing cached Green Context.",
                device_index,
                cached.comm_sms,
                len(req_groups),  # type: ignore[arg-type]
                req_groups,
            )
        if (
            rdma_legacy_mode
            and num_experts is not None
            and cached.comm_sms < min_comm_sms_for_rdma_legacy(num_experts)
        ):
            logger.warning_once(
                "Cached comm Green Context on cuda:%d has %d SMs, below "
                "FlashInfer RDMA legacy minimum %d for %d experts.",
                device_index,
                cached.comm_sms,
                min_comm_sms_for_rdma_legacy(num_experts),
                num_experts,
            )
        return cached

    dev = torch.device("cuda", device_index)
    try:
        props = torch.cuda.get_device_properties(dev)
        total_sms = int(props.multi_processor_count)
        major = int(props.major)
        minor = int(props.minor)
        min_sm_count, sm_alignment = get_sm_count_constraint(major, minor)
        if multi_comm:
            assert req_groups is not None
            aligned_groups, _ = align_disjoint_comm_green_ctx_sms(
                req_groups,
                total_sms,
                major,
                minor,
                num_experts=num_experts,
                rdma_legacy_mode=rdma_legacy_mode,
            )
            requested_desc: Any = req_groups
        else:
            single_req = req_groups[0] if req_groups is not None else comm_sms
            requested = resolve_requested_comm_sms(
                comm_sms=single_req,
                all2all_backend=all2all_backend,
                total_sms=total_sms,
            )
            if requested is None:
                logger.warning_once(
                    "VLLM_DBO_GREEN_CTX is enabled, but resolved comm SM count is <= 0; "
                    "falling back to standard streams."
                )
                return None
            aligned_comm_sms, _ = align_comm_green_ctx_sms(
                requested,
                total_sms,
                major,
                minor,
                num_experts=num_experts,
                rdma_legacy_mode=rdma_legacy_mode,
            )
            aligned_groups = (aligned_comm_sms,)
            requested_desc = requested
    except Exception as exc:  # noqa: BLE001 - fail open to normal streams
        logger.warning_once(
            "CUDA Green Context SM partition skipped on cuda:%d (%s); "
            "falling back to standard CUDA streams.",
            device_index,
            exc,
        )
        return None

    backend = "cuda_driver" if multi_comm else "flashinfer"
    split_result: (
        tuple[
            tuple[torch.cuda.Stream, ...],
            torch.cuda.Stream,
            tuple[int, ...],
            int,
            int,
            tuple[Any, ...],
        ]
        | None
    ) = None

    if multi_comm:
        # Prefer CUDA driver API directly for multi-group disjoint comm splits:
        # creates every disjoint comm stream directly at `comm_priority=-1`,
        # performs a single atomic `cuDevSmResourceSplitByCount(N, root, 0, S)`
        # for symmetric splits, handles asymmetric splits, and supports the
        # aligned remaining fallback.
        try:
            split_result = _split_multi_via_cuda_driver(
                dev,
                aligned_groups,
                comm_priority,
                min_sm_count=min_sm_count,
                sm_alignment=sm_alignment,
            )
        except (ImportError, AttributeError):
            if len(set(aligned_groups)) == 1:
                backend = "flashinfer"
                try:
                    (
                        fi_comm_streams,
                        fi_compute_stream,
                        fi_comm_groups,
                        fi_compute_sms,
                        fi_handles,
                    ) = _split_multi_via_flashinfer(
                        dev, len(aligned_groups), aligned_groups[0]
                    )
                    split_result = (
                        fi_comm_streams,
                        fi_compute_stream,
                        fi_comm_groups,
                        fi_compute_sms,
                        total_sms,
                        fi_handles,
                    )
                except Exception as exc:  # noqa: BLE001 - fail open
                    logger.warning_once(
                        "CUDA disjoint Green Context creation failed on cuda:%d "
                        "via flashinfer (%s: %s); falling back.",
                        device_index,
                        type(exc).__name__,
                        exc,
                    )
                    return None
            else:
                logger.warning_once(
                    "CUDA disjoint Green Context creation failed on cuda:%d: "
                    "cuda.bindings.driver unavailable for asymmetric split %s.",
                    device_index,
                    aligned_groups,
                )
                return None
        except Exception as exc:  # noqa: BLE001 - fail open to normal streams
            logger.warning_once(
                "CUDA disjoint Green Context creation failed on cuda:%d via "
                "driver API (%s: %s); falling back.",
                device_index,
                type(exc).__name__,
                exc,
            )
            return None
    else:
        aligned_comm_sms = aligned_groups[0]
        try:
            (
                fi_comm_stream,
                fi_compute_stream,
                fi_comm_sms,
                fi_compute_sms,
                fi_handles,
            ) = _split_via_flashinfer(dev, aligned_comm_sms)
            split_result = (
                (fi_comm_stream,),
                fi_compute_stream,
                (fi_comm_sms,),
                fi_compute_sms,
                total_sms,
                fi_handles,
            )
        except (ImportError, AttributeError):
            pass
        except Exception as exc:  # noqa: BLE001 - fail open to normal streams
            if _is_resource_config_error(exc):
                logger.warning_once(
                    "FlashInfer Green Context split hit resource configuration "
                    "error on cuda:%d (%s); retrying via CUDA driver API with "
                    "aligned remaining partition fallback.",
                    device_index,
                    exc,
                )
            else:
                logger.warning_once(
                    "CUDA Green Context creation failed on cuda:%d via flashinfer "
                    "(%s: %s); falling back to standard CUDA streams.",
                    device_index,
                    type(exc).__name__,
                    exc,
                )
                return None

        if split_result is None:
            backend = "cuda_driver"
            try:
                split_result = _split_multi_via_cuda_driver(
                    dev,
                    (aligned_comm_sms,),
                    comm_priority,
                    min_sm_count=min_sm_count,
                    sm_alignment=sm_alignment,
                )
            except Exception as exc:  # noqa: BLE001 - fail open to normal streams
                logger.warning_once(
                    "CUDA Green Context creation failed on cuda:%d via driver API "
                    "(%s: %s); falling back to standard CUDA streams.",
                    device_index,
                    type(exc).__name__,
                    exc,
                )
                return None

    (
        comm_streams,
        compute_stream,
        actual_comm_groups,
        actual_compute_sms,
        effective_total_sms,
        handles,
    ) = split_result

    actual_comm_sms = sum(actual_comm_groups)
    if (
        not comm_streams
        or any(s <= 0 for s in actual_comm_groups)
        or actual_comm_sms <= 0
        or actual_compute_sms <= 0
    ):
        logger.warning_once(
            "CUDA Green Context returned non-positive SM counts on cuda:%d "
            "(comm=%s, compute=%d); falling back to standard CUDA streams.",
            device_index,
            actual_comm_groups,
            actual_compute_sms,
        )
        return None

    ctx = CommComputeGreenCtx(
        device_index=device_index,
        comm_stream=comm_streams[0],
        compute_stream=compute_stream,
        comm_sms=actual_comm_sms,
        compute_sms=actual_compute_sms,
        total_sms=effective_total_sms,
        backend=backend,
        _handles=handles,
        comm_streams=comm_streams if len(comm_streams) >= 2 else (),
        comm_group_sms=actual_comm_groups if len(actual_comm_groups) >= 2 else (),
    )
    _COMM_COMPUTE_GREEN_CTXS[device_index] = ctx
    if ctx.lost_sms != 0:
        logger.warning_once(
            "CUDA Green Context SM partition on cuda:%d lost %d SM(s) to "
            "hardware alignment: comm=%s SMs, compute=%d SMs, total=%d SMs "
            "(backend=%s).",
            device_index,
            ctx.lost_sms,
            actual_comm_groups if len(actual_comm_groups) >= 2 else actual_comm_sms,
            actual_compute_sms,
            effective_total_sms,
            backend,
        )
    if ctx.has_disjoint_comm_ctxs:
        logger.info_once(
            "CUDA Green Context SM partitioning active on cuda:%d: "
            "disjoint comm=%s (total %d SMs across %d hardware GreenCtxs), "
            "compute=%d SMs (%.1f%% compute, total=%d SMs, requested=%s, "
            "backend=%s).",
            device_index,
            actual_comm_groups,
            actual_comm_sms,
            len(actual_comm_groups),
            actual_compute_sms,
            100.0 * actual_compute_sms / effective_total_sms,
            effective_total_sms,
            requested_desc,
            backend,
        )
    else:
        logger.info_once(
            "CUDA Green Context SM partitioning active on cuda:%d: "
            "comm=%d SMs, compute=%d SMs (%.1f%% compute, total=%d SMs, "
            "requested=%s, backend=%s).",
            device_index,
            actual_comm_sms,
            actual_compute_sms,
            100.0 * actual_compute_sms / effective_total_sms,
            effective_total_sms,
            requested_desc,
            backend,
        )
    return ctx


def get_comm_compute_green_ctx(
    device: torch.device | int | None = None,
) -> CommComputeGreenCtx | None:
    """Look up an initialized ``CommComputeGreenCtx`` without creating one."""
    if device is None:
        if not _COMM_COMPUTE_GREEN_CTXS:
            return None
        if not torch.cuda.is_available():
            return None
        device_index = torch.accelerator.current_device_index()
    else:
        device_index = _normalize_device_index(device)
    return _COMM_COMPUTE_GREEN_CTXS.get(device_index)


def get_cached_compute_aux_stream(
    device: torch.device | int | None = None,
) -> torch.cuda.Stream | None:
    """Return an already-created compute Green Context aux stream without
    invoking CUDA driver creation APIs (safe inside CUDA Graph capture)."""
    ctx = get_comm_compute_green_ctx(device)
    if ctx is None:
        return None
    cached = _COMPUTE_AUX_STREAMS.get(ctx.device_index)
    return cached[0] if cached is not None else None


def get_or_create_compute_aux_stream(
    device: torch.device | int | None = None,
) -> torch.cuda.Stream | None:
    """Return a cached non-blocking auxiliary stream inside the compute
    Green Context (disjoint from comm SMs, concurrent with compute_stream).
    Fails open to ``None`` when no Green Context is active."""
    ctx = get_comm_compute_green_ctx(device)
    if ctx is None:
        return None
    cached = _COMPUTE_AUX_STREAMS.get(ctx.device_index)
    if cached is not None:
        return cached[0]
    try:
        import cuda.bindings.driver as driver

        gctx_h = _check_driver_result(
            driver.cuStreamGetGreenCtx(int(ctx.compute_stream.cuda_stream)),
            "cuStreamGetGreenCtx",
        )
        if not gctx_h:
            return None
        raw_stream = _check_driver_result(
            driver.cuGreenCtxStreamCreate(
                gctx_h,
                driver.CUstream_flags.CU_STREAM_NON_BLOCKING,
                0,
            ),
            "cuGreenCtxStreamCreate(compute_aux)",
        )
        aux_stream = cast(
            torch.cuda.Stream,
            torch.cuda.ExternalStream(
                int(raw_stream),
                device=torch.device("cuda", ctx.device_index),
            ),
        )
        _COMPUTE_AUX_STREAMS[ctx.device_index] = (aux_stream, raw_stream)
        logger.info_once(
            "CUDA Green Context compute aux stream active on cuda:%d "
            "(%d compute SMs, isolated from %d comm SMs).",
            ctx.device_index,
            ctx.compute_sms,
            ctx.comm_sms,
        )
        return aux_stream
    except Exception as exc:  # noqa: BLE001 - optional driver path
        logger.warning_once(
            "Failed to create compute Green Context aux stream on cuda:%d "
            "(%s); falling back to standard prefetch stream.",
            ctx.device_index,
            exc,
        )
        return None


def get_or_create_comm_green_streams(
    device: torch.device | int | None = None,
    *,
    count: int = 2,
    priority: int = -1,
) -> tuple[torch.cuda.Stream, ...] | None:
    """Return ``count`` cached non-blocking CUDA streams bound to the active
    comm Green Context(s) at hardware ``priority`` (e.g. ``-1`` high priority).

    When ``ctx.has_disjoint_comm_ctxs`` is True (e.g. ``(disp_16, comb_16)``
    from a 3-way split), slot ``i`` binds to disjoint comm partition
    ``i % len(ctx.disjoint_comm_streams)`` so cooperative kernels launched on
    ``streams[0]`` and ``streams[1]`` execute simultaneously on strictly
    disjoint physical SMs with zero GreenCtx-level serialization.
    """
    ctx = get_comm_compute_green_ctx(device)
    if ctx is None or count <= 0:
        return None
    try:
        import cuda.bindings.driver as driver

        base_streams = ctx.disjoint_comm_streams
        num_partitions = len(base_streams)
        gctx_cache: dict[int, tuple[Any, int]] = {}

        def _inspect_base(base_s: torch.cuda.Stream) -> tuple[Any, int]:
            raw = int(base_s.cuda_stream)
            cached_info = gctx_cache.get(raw)
            if cached_info is not None:
                return cached_info
            gctx_h = _check_driver_result(
                driver.cuStreamGetGreenCtx(raw),
                "cuStreamGetGreenCtx(comm)",
            )
            if not gctx_h:
                raise RuntimeError("cuStreamGetGreenCtx(comm) returned null handle")
            base_prio = int(
                _check_driver_result(
                    driver.cuStreamGetPriority(raw),
                    "cuStreamGetPriority(comm)",
                )
            )
            info = (gctx_h, base_prio)
            gctx_cache[raw] = info
            return info

        streams: list[torch.cuda.Stream] = []
        for slot in range(count):
            base_s = base_streams[slot % num_partitions]
            gctx_h, base_prio = _inspect_base(base_s)
            if slot < num_partitions and base_prio == priority:
                streams.append(base_s)
                continue
            key = (ctx.device_index, slot, priority)
            cached = _COMM_AUX_STREAMS.get(key)
            if cached is not None:
                streams.append(cached[0])
                continue
            raw_s = _check_driver_result(
                driver.cuGreenCtxStreamCreate(
                    gctx_h,
                    driver.CUstream_flags.CU_STREAM_NON_BLOCKING,
                    int(priority),
                ),
                f"cuGreenCtxStreamCreate(comm_slot_{slot})",
            )
            ext = cast(
                torch.cuda.Stream,
                torch.cuda.ExternalStream(
                    int(raw_s),
                    device=torch.device("cuda", ctx.device_index),
                ),
            )
            _COMM_AUX_STREAMS[key] = (ext, raw_s)
            streams.append(ext)
        logger.info_once(
            "CUDA Green Context comm streams active on cuda:%d "
            "(count=%d, partitions=%d, comm=%s SMs, priority=%d).",
            ctx.device_index,
            count,
            num_partitions,
            ctx.disjoint_comm_sms if num_partitions > 1 else ctx.comm_sms,
            priority,
        )
        return tuple(streams)
    except Exception as exc:  # noqa: BLE001 - optional driver path
        if ctx.has_disjoint_comm_ctxs and len(ctx.disjoint_comm_streams) >= count:
            logger.warning_once(
                "Driver priority query for disjoint comm Green Context streams "
                "failed on cuda:%d (%s); returning pre-created disjoint comm "
                "streams directly.",
                ctx.device_index,
                exc,
            )
            return ctx.disjoint_comm_streams[:count]
        logger.warning_once(
            "Failed to create comm Green Context streams on cuda:%d (%s); "
            "falling back to base comm Green Context stream.",
            ctx.device_index,
            exc,
        )
        return None


def maybe_create_comm_only_green_stream(
    comm_sms: int,
    *,
    device: torch.device | int | None = None,
    comm_priority: int = -1,
) -> tuple[torch.cuda.Stream, int] | None:
    """Create or retrieve a cached high-priority CUDA stream bound to a
    comm-only hardware Green Context (``comm_sms`` SMs) WITHOUT creating a
    compute Green Context or populating ``_COMM_COMPUTE_GREEN_CTXS``.

    Primary-context compute streams retain 100% of physical SMs (e.g. all 188
    SMs on SM120) for routed MoE and dense GEMMs, while kernels launched on
    the returned stream are hardware-confined to ``actual_comm_sms`` SMs.
    Fails open to ``None`` when CUDA or driver Green Context APIs are
    unavailable. Must be called outside CUDA Graph capture/warmup.
    """
    if comm_sms <= 0:
        return None
    if not current_platform.is_cuda() or not torch.cuda.is_available():
        return None

    device_index = _normalize_device_index(device)
    dev = torch.device("cuda", device_index)
    try:
        props = torch.cuda.get_device_properties(dev)
        total_sms = int(props.multi_processor_count)
        major = int(props.major)
        minor = int(props.minor)
        aligned_comm_sms, _ = align_comm_green_ctx_sms(
            int(comm_sms),
            total_sms,
            major,
            minor,
        )
    except Exception as exc:  # noqa: BLE001 - fail open to primary stream
        logger.warning_once(
            "Comm-only CUDA Green Context skipped on cuda:%d (%s); "
            "falling back to primary comm stream.",
            device_index,
            exc,
        )
        return None

    cache_key = (device_index, aligned_comm_sms, int(comm_priority))
    cached = _COMM_ONLY_GREEN_STREAMS.get(cache_key)
    if cached is not None:
        return (cached[0], cached[1])

    green_ctx: Any = None
    raw_stream: Any = None
    try:
        import cuda.bindings.driver as driver

        cu_dev = _check_driver_result(driver.cuDeviceGet(device_index), "cuDeviceGet")
        sm_resource = _check_driver_result(
            driver.cuDeviceGetDevResource(
                cu_dev, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            ),
            "cuDeviceGetDevResource",
        )
        groups, num_groups, _ = _check_driver_result(
            driver.cuDevSmResourceSplitByCount(1, sm_resource, 0, aligned_comm_sms),
            "cuDevSmResourceSplitByCount(comm_only)",
        )
        if int(num_groups) != 1 or len(groups) != 1:
            raise RuntimeError(
                f"cuDevSmResourceSplitByCount(comm_only) produced {num_groups} "
                "groups, expected 1"
            )
        comm_res = groups[0]
        actual_comm_sms = int(comm_res.sm.smCount)
        if actual_comm_sms <= 0:
            raise RuntimeError(
                f"cuDevSmResourceSplitByCount(comm_only) returned {actual_comm_sms} SMs"
            )
        comm_desc = _check_driver_result(
            driver.cuDevResourceGenerateDesc([comm_res], 1),
            "cuDevResourceGenerateDesc(comm_only)",
        )
        green_ctx = _check_driver_result(
            driver.cuGreenCtxCreate(
                comm_desc,
                cu_dev,
                driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
            ),
            "cuGreenCtxCreate(comm_only)",
        )
        raw_stream = _check_driver_result(
            driver.cuGreenCtxStreamCreate(
                green_ctx,
                driver.CUstream_flags.CU_STREAM_NON_BLOCKING,
                int(comm_priority),
            ),
            "cuGreenCtxStreamCreate(comm_only)",
        )
        ext_stream = cast(
            torch.cuda.Stream,
            torch.cuda.ExternalStream(int(raw_stream), device=dev),
        )
        _COMM_ONLY_GREEN_STREAMS[cache_key] = (
            ext_stream,
            actual_comm_sms,
            (green_ctx, raw_stream),
        )
        logger.info_once(
            "Comm-only CUDA Green Context active on cuda:%d: "
            "comm=%d SMs (requested=%d, priority=%d; primary context retains "
            "all %d SMs).",
            device_index,
            actual_comm_sms,
            comm_sms,
            comm_priority,
            total_sms,
        )
        return (ext_stream, actual_comm_sms)
    except Exception as exc:  # noqa: BLE001 - fail open to primary stream
        try:
            import cuda.bindings.driver as driver

            if raw_stream is not None:
                driver.cuStreamDestroy(raw_stream)
            if green_ctx is not None:
                driver.cuGreenCtxDestroy(green_ctx)
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass
        logger.warning_once(
            "Comm-only CUDA Green Context creation failed on cuda:%d (%s: %s); "
            "falling back to primary comm stream.",
            device_index,
            type(exc).__name__,
            exc,
        )
        return None


def reset_comm_compute_green_ctx_cache() -> None:
    """Clear cached Green Contexts (for unit tests)."""
    _COMM_COMPUTE_GREEN_CTXS.clear()
    _COMPUTE_AUX_STREAMS.clear()
    _COMM_AUX_STREAMS.clear()
    _COMM_ONLY_GREEN_STREAMS.clear()
