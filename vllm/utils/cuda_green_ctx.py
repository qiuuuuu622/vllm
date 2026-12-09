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
    def stream_pair(self) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        """Return ``(comm_stream, compute_stream)`` for DBO / 2-wave decode."""
        return (self.comm_stream, self.compute_stream)


_COMM_COMPUTE_GREEN_CTXS: dict[int, CommComputeGreenCtx] = {}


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


def resolve_requested_comm_sms(
    *,
    comm_sms: int | None = None,
    all2all_backend: str | None = None,
) -> int | None:
    """Resolve the requested comm SM count from args and env vars."""
    if comm_sms is not None:
        return comm_sms if comm_sms > 0 else None
    if envs.VLLM_COMM_GREEN_CTX_SMS is not None:
        return (
            envs.VLLM_COMM_GREEN_CTX_SMS if envs.VLLM_COMM_GREEN_CTX_SMS > 0 else None
        )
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
) -> tuple[torch.cuda.Stream, torch.cuda.Stream, int, int, tuple[Any, ...]]:
    import cuda.bindings.driver as driver

    cu_dev = _check_driver_result(driver.cuDeviceGet(dev.index), "cuDeviceGet")
    sm_resource = _check_driver_result(
        driver.cuDeviceGetDevResource(
            cu_dev, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        ),
        "cuDeviceGetDevResource",
    )
    groups, num_groups, remaining = _check_driver_result(
        driver.cuDevSmResourceSplitByCount(1, sm_resource, 0, comm_sms),
        "cuDevSmResourceSplitByCount",
    )
    if int(num_groups) != 1 or len(groups) != 1:
        raise RuntimeError(
            f"cuDevSmResourceSplitByCount produced {num_groups} groups, expected 1"
        )

    partitions = (groups[0], remaining)
    priorities = (comm_priority, 0)
    green_ctxs: list[Any] = []
    raw_streams: list[Any] = []
    try:
        for split_res, priority in zip(partitions, priorities):
            desc = _check_driver_result(
                driver.cuDevResourceGenerateDesc([split_res], 1),
                "cuDevResourceGenerateDesc",
            )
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
        int(partitions[0].sm.smCount),
        int(partitions[1].sm.smCount),
        (*green_ctxs, *raw_streams),
    )


def maybe_create_comm_compute_green_ctx(
    device: torch.device | int | None = None,
    *,
    comm_sms: int | None = None,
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

    requested = resolve_requested_comm_sms(
        comm_sms=comm_sms, all2all_backend=all2all_backend
    )
    if requested is None:
        logger.warning_once(
            "VLLM_DBO_GREEN_CTX is enabled, but resolved comm SM count is <= 0; "
            "falling back to standard streams."
        )
        return None

    dev = torch.device("cuda", device_index)
    try:
        props = torch.cuda.get_device_properties(dev)
        total_sms = int(props.multi_processor_count)
        aligned_comm_sms, _ = align_comm_green_ctx_sms(
            requested,
            total_sms,
            int(props.major),
            int(props.minor),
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
    try:
        (
            comm_stream,
            compute_stream,
            actual_comm_sms,
            actual_compute_sms,
            handles,
        ) = _split_via_flashinfer(dev, aligned_comm_sms)
    except (ImportError, AttributeError):
        backend = "cuda_driver"
        try:
            (
                comm_stream,
                compute_stream,
                actual_comm_sms,
                actual_compute_sms,
                handles,
            ) = _split_via_cuda_driver(dev, aligned_comm_sms, comm_priority)
        except Exception as exc:  # noqa: BLE001 - fail open to normal streams
            logger.warning_once(
                "CUDA Green Context creation failed on cuda:%d via driver API "
                "(%s: %s); falling back to standard CUDA streams.",
                device_index,
                type(exc).__name__,
                exc,
            )
            return None
    except Exception as exc:  # noqa: BLE001 - fail open to normal streams
        logger.warning_once(
            "CUDA Green Context creation failed on cuda:%d via flashinfer "
            "(%s: %s); falling back to standard CUDA streams.",
            device_index,
            type(exc).__name__,
            exc,
        )
        return None

    ctx = CommComputeGreenCtx(
        device_index=device_index,
        comm_stream=comm_stream,
        compute_stream=compute_stream,
        comm_sms=actual_comm_sms,
        compute_sms=actual_compute_sms,
        total_sms=total_sms,
        backend=backend,
        _handles=handles,
    )
    _COMM_COMPUTE_GREEN_CTXS[device_index] = ctx
    logger.info_once(
        "CUDA Green Context SM partitioning active on cuda:%d: "
        "comm=%d SMs, compute=%d SMs (total=%d SMs, backend=%s).",
        device_index,
        actual_comm_sms,
        actual_compute_sms,
        total_sms,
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


def reset_comm_compute_green_ctx_cache() -> None:
    """Clear cached Green Contexts (for unit tests)."""
    _COMM_COMPUTE_GREEN_CTXS.clear()
