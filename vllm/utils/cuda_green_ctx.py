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

    @property
    def lost_sms(self) -> int:
        """SMs unaccounted for after hardware alignment (0 when lossless)."""
        return self.total_sms - (self.comm_sms + self.compute_sms)

    @property
    def stream_pair(self) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        """Return ``(comm_stream, compute_stream)`` for DBO / 2-wave decode."""
        return (self.comm_stream, self.compute_stream)


_COMM_COMPUTE_GREEN_CTXS: dict[int, CommComputeGreenCtx] = {}
_COMPUTE_AUX_STREAMS: dict[int, tuple[torch.cuda.Stream, Any]] = {}
_COMM_AUX_STREAMS: dict[tuple[int, int, int], tuple[torch.cuda.Stream, Any]] = {}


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


def _split_via_flashinfer(
    dev: torch.device,
    comm_sms: int,
) -> tuple[torch.cuda.Stream, torch.cuda.Stream, int, int, tuple[Any, ...]]:
    from flashinfer.green_ctx import split_device_green_ctx

    # FlashInfer's create_green_ctx_streams wraps external streams against the
    # active torch CUDA device, so bind `dev` explicitly.
    with torch.accelerator.device_index(dev.index):
        streams, resources = split_device_green_ctx(dev, 1, comm_sms)
    if len(streams) != 2 or len(resources) != 2:
        raise RuntimeError(
            f"Expected 2 Green Context partitions from flashinfer, "
            f"got {len(streams)} streams and {len(resources)} resources"
        )
    actual_comm = int(resources[0].sm.smCount)
    actual_compute = int(resources[1].sm.smCount)
    return (
        cast(torch.cuda.Stream, streams[0]),
        cast(torch.cuda.Stream, streams[1]),
        actual_comm,
        actual_compute,
        tuple(resources),
    )


def _split_via_cuda_driver(
    dev: torch.device,
    comm_sms: int,
    comm_priority: int,
    *,
    min_sm_count: int = 1,
    sm_alignment: int = 1,
) -> tuple[torch.cuda.Stream, torch.cuda.Stream, int, int, int, tuple[Any, ...]]:
    import cuda.bindings.driver as driver

    cu_dev = _check_driver_result(driver.cuDeviceGet(dev.index), "cuDeviceGet")
    sm_resource = _check_driver_result(
        driver.cuDeviceGetDevResource(
            cu_dev, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        ),
        "cuDeviceGetDevResource",
    )
    hw_total_sms = int(sm_resource.sm.smCount)
    groups, num_groups, remaining = _check_driver_result(
        driver.cuDevSmResourceSplitByCount(1, sm_resource, 0, comm_sms),
        "cuDevSmResourceSplitByCount",
    )
    if int(num_groups) != 1 or len(groups) != 1:
        raise RuntimeError(
            f"cuDevSmResourceSplitByCount produced {num_groups} groups, expected 1"
        )

    comm_res = groups[0]
    compute_res = remaining
    actual_comm = int(comm_res.sm.smCount)
    actual_compute = int(compute_res.sm.smCount)
    if actual_comm <= 0 or actual_compute <= 0:
        raise RuntimeError(
            f"cuDevSmResourceSplitByCount returned non-positive SM partition "
            f"(comm={actual_comm}, compute={actual_compute}, total={hw_total_sms})"
        )

    green_ctxs: list[Any] = []
    raw_streams: list[Any] = []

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
        comm_desc = _check_driver_result(
            driver.cuDevResourceGenerateDesc([comm_res], 1),
            "cuDevResourceGenerateDesc(comm)",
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

    _enable_flashinfer_cake_sm_partitions()
    comm_stream = torch.cuda.ExternalStream(int(raw_streams[0]), device=dev)
    compute_stream = torch.cuda.ExternalStream(int(raw_streams[1]), device=dev)
    return (
        comm_stream,
        compute_stream,
        actual_comm,
        actual_compute,
        hw_total_sms,
        (*green_ctxs, *raw_streams),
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
    all2all_backend: str | None = None,
    num_experts: int | None = None,
    rdma_legacy_mode: bool = False,
    comm_priority: int = -1,
    force_enable: bool = False,
) -> CommComputeGreenCtx | None:
    """Create or retrieve cached disjoint ``(comm, compute)`` Green Contexts.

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

    device_index = _normalize_device_index(device)
    cached = _COMM_COMPUTE_GREEN_CTXS.get(device_index)
    if cached is not None:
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
        requested = resolve_requested_comm_sms(
            comm_sms=comm_sms,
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
    except Exception as exc:  # noqa: BLE001 - fail open to normal streams
        logger.warning_once(
            "CUDA Green Context SM partition skipped on cuda:%d (%s); "
            "falling back to standard CUDA streams.",
            device_index,
            exc,
        )
        return None

    backend = "flashinfer"
    split_result: (
        tuple[torch.cuda.Stream, torch.cuda.Stream, int, int, int, tuple[Any, ...]]
        | None
    ) = None
    try:
        (
            fi_comm_stream,
            fi_compute_stream,
            fi_comm_sms,
            fi_compute_sms,
            fi_handles,
        ) = _split_via_flashinfer(dev, aligned_comm_sms)
        split_result = (
            fi_comm_stream,
            fi_compute_stream,
            fi_comm_sms,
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
            split_result = _split_via_cuda_driver(
                dev,
                aligned_comm_sms,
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
        comm_stream,
        compute_stream,
        actual_comm_sms,
        actual_compute_sms,
        effective_total_sms,
        handles,
    ) = split_result

    if actual_comm_sms <= 0 or actual_compute_sms <= 0:
        logger.warning_once(
            "CUDA Green Context returned non-positive SM counts on cuda:%d "
            "(comm=%d, compute=%d); falling back to standard CUDA streams.",
            device_index,
            actual_comm_sms,
            actual_compute_sms,
        )
        return None

    ctx = CommComputeGreenCtx(
        device_index=device_index,
        comm_stream=comm_stream,
        compute_stream=compute_stream,
        comm_sms=actual_comm_sms,
        compute_sms=actual_compute_sms,
        total_sms=effective_total_sms,
        backend=backend,
        _handles=handles,
    )
    _COMM_COMPUTE_GREEN_CTXS[device_index] = ctx
    if ctx.lost_sms != 0:
        logger.warning_once(
            "CUDA Green Context SM partition on cuda:%d lost %d SM(s) to "
            "hardware alignment: comm=%d SMs, compute=%d SMs, total=%d SMs "
            "(backend=%s).",
            device_index,
            ctx.lost_sms,
            actual_comm_sms,
            actual_compute_sms,
            effective_total_sms,
            backend,
        )
    logger.info_once(
        "CUDA Green Context SM partitioning active on cuda:%d: "
        "comm=%d SMs, compute=%d SMs (%.1f%% compute, total=%d SMs, "
        "requested=%d, backend=%s).",
        device_index,
        actual_comm_sms,
        actual_compute_sms,
        100.0 * actual_compute_sms / effective_total_sms,
        effective_total_sms,
        requested,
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
    comm Green Context at hardware ``priority`` (e.g. ``-1`` high priority).

    Uses ``cuStreamGetGreenCtx`` + ``cuGreenCtxStreamCreate`` because
    ``flashinfer.green_ctx.split_device_green_ctx`` creates its default comm
    stream at priority 0. Fails open to ``None`` if unavailable.
    """
    ctx = get_comm_compute_green_ctx(device)
    if ctx is None or count <= 0:
        return None
    try:
        import cuda.bindings.driver as driver

        raw_comm = int(ctx.comm_stream.cuda_stream)
        gctx_h = _check_driver_result(
            driver.cuStreamGetGreenCtx(raw_comm),
            "cuStreamGetGreenCtx(comm)",
        )
        if not gctx_h:
            return None
        base_prio = int(
            _check_driver_result(
                driver.cuStreamGetPriority(raw_comm),
                "cuStreamGetPriority(comm)",
            )
        )
        streams: list[torch.cuda.Stream] = []
        for slot in range(count):
            if slot == 0 and base_prio == priority:
                streams.append(ctx.comm_stream)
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
            "(count=%d, comm=%d SMs, priority=%d).",
            ctx.device_index,
            count,
            ctx.comm_sms,
            priority,
        )
        return tuple(streams)
    except Exception as exc:  # noqa: BLE001 - optional driver path
        logger.warning_once(
            "Failed to create comm Green Context streams on cuda:%d (%s); "
            "falling back to base comm Green Context stream.",
            ctx.device_index,
            exc,
        )
        return None


def reset_comm_compute_green_ctx_cache() -> None:
    """Clear cached Green Contexts (for unit tests)."""
    _COMM_COMPUTE_GREEN_CTXS.clear()
    _COMPUTE_AUX_STREAMS.clear()
    _COMM_AUX_STREAMS.clear()
