# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCIe copy-engine ring: reduce-scatter / all-gather and BF16 / INT8 all-reduce."""

import inspect
import math
import os
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import envs
from vllm.distributed.device_communicators.pcie_ipc_envelope import (
    StrategyCurve,
    TimerFn,
    build_env_signature,
    calibrate_strategy_curve,
    make_calibration_input,
    time_cuda_op,
    time_cuda_op_cudagraph,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# Above the default compute priority: every ring step needs SMs for its flag and
# reduce kernels, and at equal priority a compute grid that fills the register
# file (SM120 sparse MLA prefill) holds them until it drains.
_RING_STREAM_PRIORITY = -1
# Startup calibration probes gathered sizes up to here: the ring's lead over
# NCCL only grows with the bytes.
_CALIBRATION_MAX_BYTES = 64 << 20
# Successive probes are about this much larger.
_CALIBRATION_STEP = 1.25
SHARDED_OPS = ("all_gather", "reduce_scatter")
DEFAULT_MAX_BYTES = 256 << 20
MIN_AUTO_MAX_BYTES = 16 << 20
DEFAULT_DBO_AG_SUBFLOOR_BYTES = 256 << 10
_DMA_BYTE_ALIGN = 16
_TORCH_IS_CAPTURING = torch.cuda.is_current_stream_capturing
# Creation-ordered weakrefs to active PcieDmaRing instances (SPMD deterministic
# order across ranks so multi-ring flushes never invert barrier ordering).
_ACTIVE_DMA_RINGS: list[weakref.ref["PcieDmaRing"]] = []


def _iter_active_dma_rings() -> list["PcieDmaRing"]:
    live: list[PcieDmaRing] = []
    kept: list[weakref.ref[PcieDmaRing]] = []
    for ref in _ACTIVE_DMA_RINGS:
        ring = ref()
        if ring is not None:
            kept.append(ref)
            if not ring.disabled and ring.runtime is not None:
                live.append(ring)
    if len(kept) != len(_ACTIVE_DMA_RINGS):
        _ACTIVE_DMA_RINGS[:] = kept
    return live


def _register_active_dma_ring(ring: "PcieDmaRing") -> None:
    if any(ref() is ring for ref in _ACTIVE_DMA_RINGS):
        return
    _ACTIVE_DMA_RINGS.append(weakref.ref(ring))


def _unregister_active_dma_ring(ring: "PcieDmaRing") -> None:
    _ACTIVE_DMA_RINGS[:] = [
        ref
        for ref in _ACTIVE_DMA_RINGS
        if (obj := ref()) is not None and obj is not ring
    ]


def flush_pending_pcie_dma_retire() -> None:
    """Flush any pending eager hierarchical ping-pong retire before external
    CUDA graph replay (O(1) no-op when no bank is unretired)."""
    if not _ACTIVE_DMA_RINGS:
        return
    for ring in _iter_active_dma_rings():
        flush = getattr(ring.runtime, "flush_hier_retire", None)
        if flush is not None:
            flush()


@contextmanager
def pcie_dma_hier_capture_scope() -> Iterator[None]:
    """Scope multi-layer FULL CUDA graph capture so FlashInfer hierarchical
    collectives ping-pong across scratch banks 0/1 and emit a single trailing
    retire at the end of the captured graph."""
    if not _ACTIVE_DMA_RINGS:
        yield
        return
    with ExitStack() as stack:
        for ring in _iter_active_dma_rings():
            scope = getattr(ring.runtime, "hier_capture_scope", None)
            if scope is not None:
                stack.enter_context(scope())
        yield


def _is_stream_capturing(inp: torch.Tensor) -> bool:
    fn = torch.cuda.is_current_stream_capturing
    if inp.is_cuda or fn is not _TORCH_IS_CAPTURING:
        return bool(fn())
    return False


def _is_dma_pointer_aligned(tensor: torch.Tensor) -> bool:
    """Whether a tensor meets the 16-byte alignment required by PCIe DMA."""
    return bool(
        tensor.numel() > 0
        and tensor.is_contiguous()
        and (tensor.storage_offset() * tensor.element_size()) % _DMA_BYTE_ALIGN == 0
        and tensor.data_ptr() % _DMA_BYTE_ALIGN == 0
    )


def _is_ragged_dma_aligned(tensor: torch.Tensor) -> bool:
    """Alignment check for ragged DMA allowing 0-element local shards."""
    if tensor.numel() == 0:
        return bool(tensor.is_contiguous())
    return _is_dma_pointer_aligned(tensor)


def _is_retargeted_replay_error(exc: BaseException) -> bool:
    msg = str(exc)
    return "cudaGraphExecMemcpyNodeSetParams1D" in msg or "cudaErrorInvalidValue" in msg


def _probe_sharded_retarget_host_only(
    runtime: Any,
    dtype: torch.dtype,
    device: torch.device,
    world_size: int,
) -> bool:
    """Host-only probe of `cudaGraphExecMemcpyNodeSetParams1D` on prepared
    sharded replay rings without launching any GPU graph or collective.

    Returns True if retargeting failed and sharded eager replay must be
    disabled across all ranks.
    """
    replays_map = getattr(runtime, "_sharded_replays", None)
    if not isinstance(replays_map, dict):
        return False
    replays = replays_map.get(dtype)
    if not replays:
        return False
    try:
        import cuda.bindings.runtime as cudart
    except ImportError:
        return False

    cap, rs_ring, ag_ring = replays[0]
    if not isinstance(cap, int) or cap <= 0:
        return False
    elem_size = torch.empty((), dtype=dtype).element_size()
    shard_bytes = cap * elem_size
    probe_buf = torch.zeros(cap * max(1, world_size), dtype=dtype, device=device)
    probe_ptr = probe_buf.data_ptr()
    kind = cudart.cudaMemcpyKind.cudaMemcpyDefault

    for ring in (ag_ring, rs_ring):
        exec_handle = getattr(ring, "_exec", None)
        nodes = getattr(ring, "_nodes", None)
        if exec_handle is None or not nodes:
            continue
        send_role = getattr(ring, "SEND", 0)
        fixed_role = getattr(ring, "FIXED", 2)
        target = next(
            (n for n in nodes if n[1] == send_role and n[4] > 0),
            next((n for n in nodes if n[1] == fixed_role and n[4] > 0), None),
        )
        if target is None:
            continue
        node, role, chunk, offset, capacity, fixed, fixed_src = target
        nbytes = min(max(shard_bytes - offset, 0), capacity)
        if nbytes <= 0:
            continue
        if role == send_role:
            dst = fixed
            src = probe_ptr + chunk * shard_bytes + offset
        else:
            dst = fixed
            src = fixed_src
        try:
            res = cudart.cudaGraphExecMemcpyNodeSetParams1D(
                exec_handle, node, dst, src, nbytes, kind
            )
            err = res[0] if isinstance(res, tuple) else res
            if int(err) != 0:
                logger.warning_once(
                    "PCIe DMA ring host retarget probe returned CUDA error %s; "
                    "will disable sharded eager replay across ranks.",
                    err,
                )
                return True
        except RuntimeError as exc:
            if not _is_retargeted_replay_error(exc):
                raise
            logger.warning_once(
                "PCIe DMA ring host retarget probe failed (%s); "
                "will disable sharded eager replay across ranks.",
                exc,
            )
            return True
    return False


def resolve_pcie_dma_max_bytes(
    vllm_config: Any | None = None,
    *,
    max_mb_override: int = 0,
    token_multiplier: int = 1,
) -> int:
    """Size the PCIe DMA ring byte bound tightly to the workload's peak BF16 tensor.

    When `max_mb_override > 0`, returns `max_mb_override << 20`. Otherwise uses
    `min(256 MiB, max(16 MiB, next_pow2(max_num_batched_tokens * token_multiplier
    * hidden_size * 2)))` when `vllm_config` exposes both dimensions, falling
    back to `256 MiB`. DP groups pass `token_multiplier=world_size` because
    `max_num_batched_tokens` is per DP rank while gathered payloads span all ranks.
    """
    if max_mb_override < 0:
        raise ValueError(f"VLLM_PCIE_DMA_MAX_MB must be >= 0, got {max_mb_override}")
    if token_multiplier <= 0:
        raise ValueError(f"token_multiplier must be >= 1, got {token_multiplier}")
    if max_mb_override > 0:
        return max_mb_override << 20
    if vllm_config is None:
        return DEFAULT_MAX_BYTES
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return DEFAULT_MAX_BYTES
    hidden = model_config.get_hidden_size()
    tokens = getattr(scheduler_config, "max_num_batched_tokens", None)
    if not hidden or hidden <= 0 or not tokens or tokens <= 0:
        return DEFAULT_MAX_BYTES
    peak_bytes = int(tokens) * int(token_multiplier) * int(hidden) * 2
    next_pow2 = 1 << (peak_bytes - 1).bit_length()
    return min(DEFAULT_MAX_BYTES, max(MIN_AUTO_MAX_BYTES, next_pow2))


def resolve_pcie_dma_dbo_ag_subfloor_bytes(
    dbo_min_kb: int,
    sharded_min_bytes: int,
    *,
    dbo_min_kb_is_set: bool = False,
) -> int:
    """Resolve the DBO all-gather subfloor in bytes for `PcieDmaRing`.

    Under compute-contended DBO on shared-bus PCIe, copy-engine DMA
    all-gathers outperform SM-contended NCCL below the idle
    `sharded_min_bytes` floor (e.g. 1 MiB token-parallel SWA window gathers).
    When `sharded_min_bytes > 0` and `VLLM_AG_PCIE_DMA_DBO_MIN_KB` is unset,
    defaults to `min(sharded_min_bytes, 256 KiB)`; an explicit
    `VLLM_AG_PCIE_DMA_DBO_MIN_KB=0` disables the subfloor.
    """
    if dbo_min_kb < 0:
        raise ValueError(f"VLLM_AG_PCIE_DMA_DBO_MIN_KB must be >= 0, got {dbo_min_kb}")
    if sharded_min_bytes <= 0:
        return 0
    if dbo_min_kb > 0:
        return min(sharded_min_bytes, dbo_min_kb << 10)
    if dbo_min_kb_is_set:
        return 0
    return min(sharded_min_bytes, DEFAULT_DBO_AG_SUBFLOOR_BYTES)


_LOSSY_AR_CODECS = (
    "i8",
    "i8_ring",
    "i8_a2a",
    "i8h",
    "i8h_ring",
    "i8h_a2a",
    "i8h_fp4",
    "mx",
    "mx_ring",
    "mx_a2a",
    "fp4",
    "fp4_ring",
    "fp4_a2a",
)
_VALID_AR_CODECS = ("bf16", *_LOSSY_AR_CODECS)
_AR_CODEC_FALLBACKS: dict[str, tuple[str, ...]] = {
    "i8h_fp4": ("i8h_ring", "i8"),
    "fp4_ring": ("i8h_ring", "i8"),
    "fp4_a2a": ("i8h_a2a", "i8"),
    "fp4": ("i8h", "i8"),
}


def _normalize_b12x_stream_memops(value: str | None) -> str:
    """Normalize FlashInfer B12X stream memops mode to 'off', 'write', or 'full'."""
    raw = (value or "").strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        return "off"
    if raw in ("1", "true", "on", "yes", "full", "memop", "write_wait", "write-wait"):
        return "full"
    if raw in ("write", "write_only", "write-only"):
        return "write"
    return raw


def _parse_b12x_int_env(name: str, default: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _normalize_ar_codec(ar_codec: str) -> str:
    raw = (ar_codec or "").strip().lower()
    if raw in _VALID_AR_CODECS:
        return raw
    raise ValueError(
        f"Unsupported PCIe DMA all-reduce codec: {ar_codec!r}. "
        f"Expected one of {_VALID_AR_CODECS}."
    )


def resolve_pcie_dma_ar_codec(
    *,
    lossy_all_reduce: bool,
    all_reduce_min_bytes: int,
    codec_override: str = "",
) -> str:
    """Resolve the PCIe DMA ring all-reduce codec from config and env override.

    When `codec_override` is empty, defaults to `"i8"` if
    `lossy_all_reduce and all_reduce_min_bytes > 0` else `"bf16"`.
    An explicit lossy override (`"i8"`, `"i8_ring"`, `"i8_a2a"`, `"i8h"`,
    `"i8h_ring"`, `"i8h_a2a"`, `"mx"`, `"mx_ring"`, `"mx_a2a"`) applies only
    when `lossy_all_reduce` is enabled so lossless contracts stay intact.
    """
    raw = (codec_override or "").strip().lower()
    if raw and raw not in _VALID_AR_CODECS:
        raise ValueError(
            f"Unsupported PCIe DMA all-reduce codec: {codec_override!r}. "
            f"Expected '' or one of {_VALID_AR_CODECS}."
        )
    if all_reduce_min_bytes <= 0:
        return "bf16"
    if not lossy_all_reduce:
        if raw in _LOSSY_AR_CODECS:
            logger.warning_once(
                "Ignoring VLLM_PCIE_DMA_AR_CODEC=%r because "
                "CommConfig.lossy_all_reduce is disabled; using lossless 'bf16'.",
                codec_override,
            )
        return "bf16"
    return raw or "i8"


_RS_CODECS = frozenset(
    {"i8_ring", "i8_a2a", "i8h_ring", "i8h_a2a", "fp4_ring", "fp4_a2a"}
)
_RS_CODEC_FALLBACKS: dict[str, tuple[str, ...]] = {
    "i8h_ring": ("i8_ring", ""),
    "i8h_a2a": ("i8_a2a", ""),
    "fp4_ring": ("i8h_ring", "i8_ring", ""),
    "fp4_a2a": ("i8h_a2a", "i8_a2a", ""),
}


def _normalize_rs_codec(rs_codec: str) -> str:
    raw = (rs_codec or "").strip().lower()
    if raw in ("", "bf16"):
        return ""
    if raw in _RS_CODECS:
        return raw
    raise ValueError(
        f"Unsupported PCIe DMA reduce-scatter codec: {rs_codec!r}. "
        "Expected '', 'bf16', 'i8_ring', 'i8_a2a', 'i8h_ring', 'i8h_a2a', "
        "'fp4_ring', or 'fp4_a2a'."
    )


_AG_CODECS = frozenset({"fp8_ring", "mxfp8_ring", "fp4_ring"})
_AG_CODEC_FALLBACKS: dict[str, tuple[str, ...]] = {
    "fp4_ring": ("mxfp8_ring", "fp8_ring", ""),
    "mxfp8_ring": ("fp8_ring", ""),
    "fp8_ring": ("",),
}


def _normalize_ag_codec(ag_codec: str) -> str:
    raw = (ag_codec or "").strip().lower()
    if raw in ("", "none", "bf16"):
        return ""
    if raw == "mx_ring":
        return "mxfp8_ring"
    if raw in _AG_CODECS:
        return raw
    raise ValueError(
        f"Unsupported PCIe DMA all-gather codec: {ag_codec!r}. "
        "Expected '', 'none', 'bf16', 'fp8_ring', 'mxfp8_ring', or 'fp4_ring'."
    )


class PcieDmaRing:
    """Prepared FlashInfer B12X DMA transport for large BF16 collectives.

    Dim-0 all-gather transfers BF16 words on the wire; dim-0 reduce-scatter
    transfers BF16 by default or compressed block INT8 / INT8+RHT / block-16
    NVFP4 when `rs_codec` is `"i8_ring"`, `"i8_a2a"`, `"i8h_ring"`,
    `"i8h_a2a"`, `"fp4_ring"`, or `"fp4_a2a"`; all-reduce
    transfers lossless BF16 (`ar_codec="bf16"`) or compressed
    INT8/INT8+RHT/MXFP8 (`"i8"`, `"i8_ring"`, `"i8_a2a"`, `"i8h"`,
    `"i8h_ring"`, `"i8h_a2a"`, `"mx"`, `"mx_ring"`, `"mx_a2a"`). A zero minimum
    disables that use.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        all_reduce_min_bytes: int,
        sharded_min_bytes: int,
        max_bytes: int = DEFAULT_MAX_BYTES,
        replay_numels: Sequence[int] = (),
        shard_numels: Sequence[int] = (),
        rs_codec: str = "",
        ag_codec: str = "",
        sharded_subfloor_bytes: int = 0,
        ar_codec: str = "i8",
        allow_large_ar_eager_replay: bool = True,
    ):
        self.disabled = True
        # Op -> where it beats NCCL, by gathered bytes (`calibrate`).
        self.curves: dict[str, StrategyCurve[str]] = {}
        self.world_size = dist.get_world_size(group)
        self.all_reduce_min_bytes = all_reduce_min_bytes
        self.sharded_min_bytes = sharded_min_bytes
        self.ar_codec = (
            _normalize_ar_codec(ar_codec) if all_reduce_min_bytes > 0 else ""
        )
        self.rs_codec = _normalize_rs_codec(rs_codec) if sharded_min_bytes > 0 else ""
        self.ag_codec = _normalize_ag_codec(ag_codec) if sharded_min_bytes > 0 else ""
        self.max_numel = max_bytes // 2
        self.runtime = None
        self.shard_capacity: int = 0
        self.fp8_stage_stride: int = 0
        self._small_replay_numels: frozenset[int] = frozenset()
        self._disable_sharded_eager_replay = False
        enabled = [b for b in (all_reduce_min_bytes, sharded_min_bytes) if b > 0]
        if not enabled or min(enabled) > max_bytes:
            return
        min_bytes = min(enabled)
        try:
            from b12x.comm import pcie
            from b12x.comm.pcie._dma_preparation import prepared_call
            from b12x.comm.pcie.pcie_dma import (
                FP8_QUANT_BLOCK,
                SUPPORTED_WORLD_SIZES,
            )
            from b12x.preparation import PreparationSession
        except ImportError as e:
            logger.warning("PCIe DMA ring requires FlashInfer B12X: %s", e)
            return
        if self.world_size not in SUPPORTED_WORLD_SIZES or not pcie.is_supported(
            device
        ):
            logger.warning("PCIe DMA ring is unavailable for this GPU group")
            return

        self.device = device
        ar_fp8: str | None = (
            self.ar_codec if self.ar_codec in _LOSSY_AR_CODECS else None
        )
        self.alignment = self.world_size * (FP8_QUANT_BLOCK if ar_fp8 else 8)
        dma_kwargs: dict[str, Any] = {
            "exchange_group": group,
            "device": device,
            "max_bytes": max_bytes,
            "fp8": ar_fp8,
            "stream_priority": _RING_STREAM_PRIORITY,
        }
        self.runtime = self._init_dma_runtime(pcie, dma_kwargs)
        self.shard_capacity = int(getattr(self.runtime, "shard_capacity", 0))
        self.fp8_stage_stride = int(getattr(self.runtime, "_fp8_stage_stride", 0))
        self.session = PreparationSession(device=device, autotune=False)
        query = pcie.query_from_runtime(
            self.runtime, surface="DmaAllReduce.all_reduce", call={}
        )
        self.plan = pcie.plan(query, runtime=self.runtime)
        prime = torch.zeros(self.alignment, dtype=torch.bfloat16, device=device)
        prime_out = torch.empty_like(prime)
        self.prepared = self.session.prepare(
            (
                self.plan.request(
                    name="pcie_dma_ring",
                    prepare_call=lambda state: prepared_call(
                        state, inp=prime, out=prime_out
                    ),
                ),
            )
        )
        self.runtime.min_bytes = min_bytes
        exact_sizes = tuple(
            n
            for n in replay_numels
            if all_reduce_min_bytes > 0
            and all_reduce_min_bytes <= n * 2 <= max_bytes
            and n % self.alignment == 0
        )
        # Exact capacities preserve the native ring's reduction order.
        self._small_replay_numels = frozenset(
            n for n in exact_sizes if n * 2 <= (40 << 20)
        )
        # Dim-0 reduce-scatter and all-gather replay one graph per covering
        # shard capacity instead of launching every ring step from the host.
        shard_align = FP8_QUANT_BLOCK if self.rs_codec else 8
        shard_min_bytes = (
            min(sharded_min_bytes, sharded_subfloor_bytes)
            if sharded_subfloor_bytes > 0
            else sharded_min_bytes
        )
        shard_sizes = tuple(
            n
            for n in shard_numels
            if sharded_min_bytes > 0
            and shard_min_bytes <= n * self.world_size * 2 <= max_bytes
            and n % shard_align == 0
        )
        sharded_replay_env = envs.VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY
        if sharded_replay_env is None:
            use_sharded_replay = not bool(
                getattr(self.runtime, "eager_epoch_enabled", False)
            )
        else:
            use_sharded_replay = bool(sharded_replay_env)
        if not use_sharded_replay and shard_sizes:
            shard_sizes = ()
            self._disable_sharded_eager_replay = True

        eager_replay_max_elements: int | None = None
        eager_replay_extras = exact_sizes
        need_eager_replay = True
        if not shard_sizes:
            if all_reduce_min_bytes <= 0:
                need_eager_replay = False
            elif not allow_large_ar_eager_replay:
                if self._small_replay_numels:
                    eager_replay_max_elements = max(self._small_replay_numels)
                    eager_replay_extras = tuple(sorted(self._small_replay_numels))
                else:
                    need_eager_replay = False

        if need_eager_replay:
            with self.session.capture():
                replay_kwargs: dict[str, Any] = {
                    "plan": self.plan,
                    "extra_elements": eager_replay_extras,
                }
                if eager_replay_max_elements is not None:
                    try:
                        sig = inspect.signature(self.runtime.prepare_eager_replay)
                        if "max_elements" in sig.parameters:
                            replay_kwargs["max_elements"] = eager_replay_max_elements
                    except (TypeError, ValueError):
                        pass
                self.runtime.prepare_eager_replay(torch.bfloat16, **replay_kwargs)
                if shard_sizes:
                    self.runtime.prepare_sharded_replay(
                        torch.bfloat16, plan=self.plan, shard_elements=shard_sizes
                    )
            torch.accelerator.synchronize(device)
        if shard_sizes:
            local_replay_failed = _probe_sharded_retarget_host_only(
                self.runtime, torch.bfloat16, device, self.world_size
            )
            gathered_failures: list[bool] = [False] * self.world_size
            dist.all_gather_object(gathered_failures, local_replay_failed, group=group)
            if any(gathered_failures):
                self._disable_sharded_eager_replay = True
                logger.warning_once(
                    "PCIe DMA ring disabled sharded eager replay unanimously "
                    "across all %d ranks (probe failures=%s).",
                    self.world_size,
                    gathered_failures,
                )
        self.stream = torch.cuda.Stream(device=device, priority=_RING_STREAM_PRIORITY)
        self.disabled = False
        _register_active_dma_ring(self)
        mark_flushed = getattr(self.runtime, "mark_external_graph_flushed", None)
        if mark_flushed is not None:
            mark_flushed()
        ar_label = "BF16" if self.ar_codec in ("", "bf16") else self.ar_codec
        logger.info_once(
            "PCIe DMA ring ready (max=%d MiB): %s all-reduce >= %g MiB, %s "
            "reduce-scatter / %s all-gather >= %g MiB "
            "(DBO AG subfloor=%d KiB; 0 = off)",
            max_bytes >> 20,
            ar_label,
            all_reduce_min_bytes / (1 << 20),
            self.rs_codec or "BF16",
            self.ag_codec or "BF16",
            sharded_min_bytes / (1 << 20),
            sharded_subfloor_bytes >> 10,
        )

    def _init_dma_runtime(self, pcie: Any, dma_kwargs: dict[str, Any]) -> Any:
        requested_rs = self.rs_codec
        rs_candidates = (requested_rs, *_RS_CODEC_FALLBACKS.get(requested_rs, ()))
        requested_ag = getattr(self, "ag_codec", "")
        ag_candidates = (requested_ag, *_AG_CODEC_FALLBACKS.get(requested_ag, ()))
        requested_ar = dma_kwargs.get("fp8")
        ar_candidates: tuple[str | None, ...] = (
            (requested_ar, *_AR_CODEC_FALLBACKS.get(requested_ar, ()))
            if isinstance(requested_ar, str)
            else (requested_ar,)
        )
        first_exc: Exception | None = None
        last_exc: Exception | None = None
        for ar_codec in ar_candidates:
            for rs_codec in rs_candidates:
                for ag_codec in ag_candidates:
                    kwargs = dict(dma_kwargs)
                    kwargs["fp8"] = ar_codec
                    if rs_codec:
                        kwargs["rs_fp8"] = rs_codec
                    if ag_codec:
                        kwargs["ag_fp8"] = ag_codec
                    try:
                        runtime = pcie.DmaAllReduce(**kwargs)
                    except (ValueError, TypeError) as exc:
                        if isinstance(exc, TypeError) and not ag_codec:
                            raise
                        if first_exc is None:
                            first_exc = exc
                        last_exc = exc
                        continue
                    if ar_codec != requested_ar:
                        logger.warning_once(
                            "FlashInfer B12X rejected PCIe DMA all-reduce codec "
                            "%r (%s); falling back to %r.",
                            requested_ar,
                            first_exc,
                            ar_codec or "bf16",
                        )
                        self.ar_codec = ar_codec or "bf16"
                    if rs_codec != requested_rs:
                        logger.warning_once(
                            "FlashInfer B12X rejected PCIe DMA reduce-scatter codec "
                            "%r (%s); falling back to %r.",
                            requested_rs,
                            first_exc,
                            rs_codec or "bf16",
                        )
                        self.rs_codec = rs_codec
                    if ag_codec != requested_ag:
                        logger.warning_once(
                            "FlashInfer B12X rejected PCIe DMA all-gather codec "
                            "%r (%s); falling back to %r.",
                            requested_ag,
                            first_exc,
                            ag_codec or "bf16",
                        )
                        self.ag_codec = ag_codec
                    return runtime
        assert last_exc is not None
        raise last_exc

    def should_use(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and inp.dtype == torch.bfloat16
            and inp.device == self.device
            and _is_dma_pointer_aligned(inp)
            and 0 < self.all_reduce_min_bytes <= inp.nbytes <= self.max_numel * 2
            and inp.numel() % self.alignment == 0
        )

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        use_eager_replay: bool = True,
    ) -> torch.Tensor:
        assert self.runtime is not None
        current = torch.accelerator.current_stream(self.device)
        eager = not torch.cuda.is_current_stream_capturing()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            if out is None:
                out = self.runtime.all_reduce(
                    inp, plan=self.plan, use_eager_replay=use_eager_replay
                )
            else:
                out = self.runtime.all_reduce(
                    inp, plan=self.plan, out=out, use_eager_replay=use_eager_replay
                )
            if eager:
                inp.record_stream(self.stream)
        current.wait_stream(self.stream)
        if eager:
            out.record_stream(current)
        return out

    def supports_sharded(
        self, inp: torch.Tensor, full_numel: int, *, min_bytes: int
    ) -> bool:
        """Validate the BF16 word transport independently of routing policy."""
        return (
            not self.disabled
            and inp.dtype == torch.bfloat16
            and inp.device == self.device
            and _is_dma_pointer_aligned(inp)
            and self.sharded_min_bytes > 0
            and 0 < min_bytes <= full_numel * 2 <= self.max_numel * 2
            and full_numel % (self.world_size * 8) == 0
        )

    def _transport_key_fields(self) -> dict[str, Any]:
        """Effective FlashInfer B12X DMA transport settings that affect timing."""
        rt = self.runtime
        topo = getattr(rt, "topology_mode", None)
        if topo is None:
            topo = os.getenv("B12X_PCIE_DMA_TOPOLOGY", "").strip().lower()
        hier_cap = getattr(rt, "_hier_auto_max_wire_bytes", None)
        if hier_cap is None:
            hier_mb = _parse_b12x_int_env("B12X_PCIE_DMA_HIER_MAX_WIRE_MB", 0)
            hier_cap = max(0, hier_mb) << 20
        memops_raw = getattr(rt, "stream_memops_mode", None)
        if memops_raw is None:
            memops_raw = getattr(rt, "_stream_memops_mode", None)
        if memops_raw is None:
            memops_raw = os.getenv("B12X_PCIE_DMA_STREAM_MEMOPS", "0")
        memops = _normalize_b12x_stream_memops(str(memops_raw))
        memops_clear = ""
        if memops != "off":
            clear_raw = getattr(rt, "stream_memops_clear", None)
            if clear_raw is None:
                clear_raw = getattr(rt, "_stream_memops_clear", None)
            if clear_raw is None:
                clear_raw = os.getenv("B12X_PCIE_DMA_STREAM_MEMOPS_CLEAR", "")
            memops_clear = str(clear_raw or "").strip().lower()
        if memops == "full":
            flush = getattr(rt, "_stream_memops_flush", None)
            if flush is None:
                flush_raw = (
                    os.getenv("B12X_PCIE_DMA_STREAM_MEMOPS_FLUSH", "0").strip().lower()
                )
                flush = flush_raw not in ("", "0", "false", "off", "no")
            if flush:
                memops = "full+flush"
        pieces = getattr(rt, "_pieces_override", None)
        if pieces is None:
            pieces = _parse_b12x_int_env("B12X_PCIE_DMA_PIECES", 0)
        eager_epoch = getattr(rt, "eager_epoch_enabled", None)
        if eager_epoch is None:
            eager_epoch = (
                os.getenv("B12X_PCIE_DMA_EAGER_EPOCH", "0").strip().lower()
                not in ("", "0", "false", "off", "no")
            )
        eager_skip_piece_event = getattr(rt, "eager_skip_piece_event", None)
        if eager_skip_piece_event is None:
            eager_skip_piece_event = (
                os.getenv("B12X_PCIE_DMA_EAGER_SKIP_PIECE_EVENT", "0").strip().lower()
                not in ("", "0", "false", "off", "no")
            )
        bidir_ring = getattr(rt, "bidir_ring_enabled", None)
        if bidir_ring is None:
            bidir_ring = getattr(rt, "_bidir_ring_enabled", None)
        if bidir_ring is None:
            bidir_ring = (
                os.getenv("B12X_PCIE_DMA_BIDIR_RING", "0").strip().lower()
                not in ("", "0", "false", "off", "no")
            )
        bidir_min_wire_bytes = getattr(rt, "_bidir_min_wire_bytes", None)
        if bidir_min_wire_bytes is None:
            raw_bidir_mb = os.getenv("B12X_PCIE_DMA_BIDIR_MIN_WIRE_MB", "4").strip()
            try:
                mb = float(raw_bidir_mb)
                bidir_min_wire_bytes = int(mb * 1024 * 1024) if mb >= 0 else 4 << 20
            except ValueError:
                bidir_min_wire_bytes = 4 << 20
        sharded_eager_replay = not bool(
            getattr(self, "_disable_sharded_eager_replay", False)
        )
        return {
            "topology_mode": str(topo),
            "hier_auto_max_wire_bytes": int(hier_cap),
            "stream_memops_mode": memops,
            "stream_memops_clear": memops_clear,
            "pieces": int(pieces),
            "eager_epoch": bool(eager_epoch),
            "eager_skip_piece_event": bool(eager_skip_piece_event),
            "sharded_eager_replay": sharded_eager_replay,
            "bidir_ring": bool(bidir_ring),
            "bidir_min_wire_bytes": int(bidir_min_wire_bytes) if bidir_ring else 0,
        }

    def dispatch_signature(self) -> str:
        """What decides the sizes the ring takes, for the caches of collectives
        that time against it."""
        curves = {op: curve.to_list() for op, curve in sorted(self.curves.items())}
        tf = self._transport_key_fields()
        topo = tf["topology_mode"]
        hier_cap = tf["hier_auto_max_wire_bytes"]
        memops = tf["stream_memops_mode"]
        pieces = tf["pieces"]
        sig = f"dma_ring:{self.sharded_min_bytes}:{self.rs_codec}:{curves}"
        ag_codec = getattr(self, "ag_codec", "")
        if ag_codec:
            sig += f":ag={ag_codec}"
        if self.all_reduce_min_bytes > 0:
            ar_codec = getattr(self, "ar_codec", "")
            sig += (
                f":ar={self.all_reduce_min_bytes}:{ar_codec}:"
                f"{self.max_numel * 2}:{topo}:{hier_cap}:{memops}:{pieces}"
            )
        else:
            sig += f":t={topo}:{hier_cap}:{memops}:{pieces}"
        if tf["eager_epoch"]:
            sig += ":ep1"
        if tf["eager_skip_piece_event"]:
            sig += ":spe1"
        if tf["stream_memops_clear"]:
            sig += f":clr={tf['stream_memops_clear']}"
        if not tf["sharded_eager_replay"]:
            sig += ":ser0"
        if tf["bidir_ring"]:
            sig += f":bd1:{tf['bidir_min_wire_bytes']}"
        return sig

    def calibration_points(self, row_numel: int, max_rows: int) -> list[int]:
        """Gathered bytes of the dim-0 collectives to time: batches of
        `row_numel`-wide rows, about `_CALIBRATION_STEP` apart, from
        `sharded_min_bytes` up to `max_rows` rows."""
        row_bytes = 2 * row_numel
        top = min(max_rows * row_bytes, _CALIBRATION_MAX_BYTES, self.max_numel * 2)
        align = self.world_size * 8
        points: list[int] = []
        rows = -(-self.sharded_min_bytes // row_bytes)
        while (rows := -(-rows // align) * align) * row_bytes <= top:
            points.append(rows * row_bytes)
            rows = max(rows + align, int(rows * _CALIBRATION_STEP))
        return points

    def all_reduce_calibration_points(self, row_numel: int, max_rows: int) -> list[int]:
        """Payload bytes of the BF16 all-reduces to time: batches of
        `row_numel`-wide rows, about `_CALIBRATION_STEP` apart, from
        `all_reduce_min_bytes` up to `max_rows` rows (including the peak)."""
        if self.all_reduce_min_bytes <= 0 or row_numel <= 0 or max_rows <= 0:
            return []
        row_bytes = 2 * row_numel
        top = min(max_rows * row_bytes, _CALIBRATION_MAX_BYTES, self.max_numel * 2)
        if top < self.all_reduce_min_bytes:
            return []
        align = max(1, int(self.alignment))
        row_align = align // math.gcd(row_numel, align)
        points: list[int] = []
        rows = -(-self.all_reduce_min_bytes // row_bytes)
        while (rows := -(-rows // row_align) * row_align) * row_bytes <= top:
            points.append(rows * row_bytes)
            rows = max(rows + row_align, int(rows * _CALIBRATION_STEP))
        top_rows = (top // row_bytes // row_align) * row_align
        top_bytes = top_rows * row_bytes
        if top_bytes >= self.all_reduce_min_bytes and (
            not points or top_bytes > points[-1]
        ):
            points.append(top_bytes)
        return points

    def calibrate(
        self,
        pynccl_comm: Any,
        tune_group: ProcessGroup,
        rank: int,
        cache_file: Path,
        row_numel: int,
        max_rows: int,
        timer: TimerFn | None = None,
        *,
        sharded_cudagraph: bool | None = None,
    ) -> None:
        """Time the ring against NCCL for dim-0 all-gathers, reduce-scatters,
        and BF16/INT8 all-reduces of `row_numel`-wide BF16 rows, and dispatch
        each size to the faster. Collective over `tune_group`, where this is
        `rank`: rank 0's cache and winners rule."""
        if self.disabled or (
            self.sharded_min_bytes <= 0 and self.all_reduce_min_bytes <= 0
        ):
            return
        sharded_points = (
            self.calibration_points(row_numel, max_rows)
            if self.sharded_min_bytes > 0
            else []
        )
        ar_points = (
            self.all_reduce_calibration_points(row_numel, max_rows)
            if self.all_reduce_min_bytes > 0
            else []
        )
        if not sharded_points and not ar_points:
            return
        ws = self.world_size
        max_bytes_needed = max((*sharded_points, *ar_points))
        buffers = {
            "in": make_calibration_input(
                max_bytes_needed // 2, torch.bfloat16, self.device, rank=rank
            ),
            "out": torch.empty(
                max_bytes_needed // 2, dtype=torch.bfloat16, device=self.device
            ),
        }

        def sharded_factory(
            op: str, backend: str
        ) -> Callable[[int], Callable[[], Any]]:
            def make(full_bytes: int) -> Callable[[], Any]:
                full = full_bytes // 2
                if op == "all_gather":
                    inp, out = buffers["in"][: full // ws], buffers["out"][:full]
                    ring, nccl = self.all_gather, pynccl_comm.all_gather
                else:
                    inp, out = buffers["in"][:full], buffers["out"][: full // ws]
                    ring, nccl = self.reduce_scatter, pynccl_comm.reduce_scatter
                if backend == "dma_ring":
                    return lambda: ring(inp, out=out)
                return lambda: nccl(out, inp)

            return make

        def ar_factory(backend: str) -> Callable[[int], Callable[[], Any]]:
            def make(full_bytes: int) -> Callable[[], Any]:
                full = full_bytes // 2
                inp = buffers["in"][:full].view(-1, row_numel)
                out = buffers["out"][:full].view(-1, row_numel)
                if backend == "dma_ring":
                    return lambda: self.all_reduce(inp, out=out, use_eager_replay=False)
                return lambda: pynccl_comm.all_reduce(inp, out)

            return make

        env_sig = build_env_signature(self.device, ws, tune_group)
        transport_fields = self._transport_key_fields()
        curves: dict[str, StrategyCurve[str]] = {}
        try:
            if sharded_points:
                use_sharded_cg = (
                    bool(envs.VLLM_PCIE_DMA_SHARDED_CG_CALIB)
                    if sharded_cudagraph is None
                    else bool(sharded_cudagraph)
                )
                sharded_key_fields: dict[str, Any] = {
                    **env_sig,
                    "rs_codec": self.rs_codec,
                    "max_bytes": self.max_numel * 2,
                    **transport_fields,
                }
                if getattr(self, "ag_codec", ""):
                    sharded_key_fields["ag_codec"] = self.ag_codec
                if (use_sharded_cg and timer is None) or (
                    timer is time_cuda_op_cudagraph
                ):
                    sharded_key_fields["timing_mode"] = "cudagraph"

                with ExitStack() as sharded_stack:
                    sharded_timer: TimerFn
                    if timer is not None:
                        sharded_timer = timer
                    elif use_sharded_cg:
                        sharded_capture_stream: torch.cuda.Stream | None = None
                        if self.device.type == "cuda" and torch.cuda.is_available():
                            curr = torch.cuda.current_stream(self.device)
                            if curr == torch.cuda.default_stream(self.device):
                                sharded_capture_stream = torch.cuda.Stream(
                                    device=self.device
                                )
                                sharded_capture_stream.wait_stream(curr)
                            else:
                                sharded_capture_stream = curr
                            sharded_stack.enter_context(
                                torch.cuda.stream(sharded_capture_stream)
                            )

                        def _sharded_cg_timer(
                            fn: Callable[[], Any],
                            dev: torch.device,
                            _stream: torch.cuda.Stream | None = sharded_capture_stream,
                        ) -> float:
                            if _stream is None:
                                return time_cuda_op_cudagraph(fn, dev)
                            return time_cuda_op_cudagraph(
                                fn, dev, capture_stream=_stream
                            )

                        sharded_timer = _sharded_cg_timer
                    else:
                        sharded_timer = time_cuda_op

                    for op in SHARDED_OPS:
                        curve = calibrate_strategy_curve(
                            op_kind=f"dma_ring_{op}",
                            points=sharded_points,
                            candidates={
                                b: sharded_factory(op, b) for b in ("dma_ring", "nccl")
                            },
                            key_fields=sharded_key_fields,
                            rank=rank,
                            world_size=ws,
                            device=self.device,
                            tune_group=tune_group,
                            cache_file=cache_file,
                            timer=sharded_timer,
                        )
                        if curve is not None:
                            curves[op] = curve

            if ar_points:
                ar_key_fields: dict[str, Any] = {
                    **env_sig,
                    "ar_codec": getattr(self, "ar_codec", ""),
                    "max_bytes": self.max_numel * 2,
                    **transport_fields,
                }
                if timer is None or timer is time_cuda_op_cudagraph:
                    ar_key_fields["timing_mode"] = "cudagraph"

                with ExitStack() as stack:
                    ar_timer: TimerFn
                    if timer is not None:
                        ar_timer = timer
                    else:
                        capture_stream: torch.cuda.Stream | None = None
                        if self.device.type == "cuda" and torch.cuda.is_available():
                            curr = torch.cuda.current_stream(self.device)
                            if curr == torch.cuda.default_stream(self.device):
                                capture_stream = torch.cuda.Stream(device=self.device)
                                capture_stream.wait_stream(curr)
                            else:
                                capture_stream = curr
                            stack.enter_context(torch.cuda.stream(capture_stream))

                        def _cg_timer(
                            fn: Callable[[], Any],
                            dev: torch.device,
                            _stream: torch.cuda.Stream | None = capture_stream,
                        ) -> float:
                            if _stream is None:
                                return time_cuda_op_cudagraph(fn, dev)
                            return time_cuda_op_cudagraph(
                                fn, dev, capture_stream=_stream
                            )

                        ar_timer = _cg_timer

                    ar_curve = calibrate_strategy_curve(
                        op_kind="dma_ring_all_reduce",
                        points=ar_points,
                        candidates={b: ar_factory(b) for b in ("dma_ring", "nccl")},
                        key_fields=ar_key_fields,
                        rank=rank,
                        world_size=ws,
                        device=self.device,
                        tune_group=tune_group,
                        cache_file=cache_file,
                        timer=ar_timer,
                    )
                    if ar_curve is not None:
                        curves["all_reduce"] = ar_curve
        finally:
            buffers.clear()
        self.curves = curves

    def supports_lossless_reduce_scatter(self) -> bool:
        """Whether this ring can run lossless BF16 reduce-scatter even if
        ``rs_codec`` is compressed."""
        if self.disabled or self.runtime is None:
            return False
        if not self.rs_codec:
            return True
        if not hasattr(self, "_rs_accepts_compressed_kw"):
            import inspect

            try:
                sig = inspect.signature(self.runtime.reduce_scatter)
                self._rs_accepts_compressed_kw = "compressed" in sig.parameters
            except (TypeError, ValueError):
                self._rs_accepts_compressed_kw = False
        return bool(self._rs_accepts_compressed_kw)

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        compressed: bool | None = None,
    ) -> torch.Tensor:
        """Dim-0 BF16 reduce-scatter (BF16 or compressed wire codec)."""
        assert self.runtime is not None
        if inp.dim() < 1 or inp.shape[0] % self.world_size != 0:
            raise ValueError(
                f"PCIe DMA reduce_scatter requires dim-0 divisible by "
                f"world_size={self.world_size}, got shape={tuple(inp.shape)}"
            )
        if out is None:
            out = inp.new_empty((inp.shape[0] // self.world_size, *inp.shape[1:]))
        extra_kwargs: dict[str, Any] = {}
        if self.rs_codec and compressed is not None:
            if not self.supports_lossless_reduce_scatter():
                raise TypeError(
                    "Underlying FlashInfer PCIe DMA runtime.reduce_scatter does not "
                    "accept compressed= override"
                )
            extra_kwargs["compressed"] = bool(compressed)
        return self._run_sharded(
            self.runtime.reduce_scatter, inp, out, extra_kwargs=extra_kwargs
        )

    def all_gather(
        self,
        inp: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        compressed: bool | None = None,
    ) -> torch.Tensor:
        """BF16 dim-0 all-gather (optionally compressed via `ag_codec`)."""
        assert self.runtime is not None
        if inp.dim() < 1:
            raise ValueError(
                f"PCIe DMA all_gather requires dim >= 1, got shape={tuple(inp.shape)}"
            )
        if out is None:
            out = inp.new_empty((inp.shape[0] * self.world_size, *inp.shape[1:]))
        extra_kwargs: dict[str, Any] = (
            {"compressed": bool(compressed)}
            if getattr(self, "ag_codec", "") and compressed is not None
            else {}
        )
        return self._run_sharded(
            self.runtime.all_gather, inp, out, extra_kwargs=extra_kwargs
        )

    def supports_streamed_ag_mxfp8_bf16_dual(self) -> bool:
        """Whether the underlying FlashInfer runtime supports single-pass dual
        ``FP4 -> (MXFP8 swizzled + BF16)`` with non-cyclic 2D buffers in
        ``all_gather_ring_streamed``."""
        if self.disabled or self.runtime is None:
            return False
        if not hasattr(self, "_ag_streamed_supports_dual"):
            import inspect

            supported = False
            try:
                can_fn = getattr(self.runtime, "can_stream_flat_ring_ag", None)
                ag_fn = getattr(self.runtime, "all_gather_ring_streamed", None)
                if callable(can_fn) and callable(ag_fn):
                    supported = (
                        "mxfp8_bf16_dual" in inspect.signature(can_fn).parameters
                        and "bf16_out" in inspect.signature(ag_fn).parameters
                    )
            except (TypeError, ValueError):
                supported = False
            self._ag_streamed_supports_dual = supported
        return bool(self._ag_streamed_supports_dual)

    def supports_streamed_ag_cyclic_mxfp8(self) -> bool:
        """Whether ``all_gather_ring_streamed`` accepts 3D cyclic MXFP8 buffers.

        Always ``False``: 3D cyclic AG staging was removed to prevent
        bidirectional ``ring_stream <-> compute_stream`` PFIFO deadlocks.
        """
        return False

    def can_stream_ring_hop_ag(
        self,
        inp: torch.Tensor,
        *,
        mxfp8_direct: bool = False,
        mxfp8_bf16_dual: bool = False,
        min_shard_rows: int = 1024,
    ) -> bool:
        """Whether ``all_gather_ring_streamed`` can overlap flat-ring AG hops
        with compute on ``inp``."""
        rt = self.runtime
        if (
            self.disabled
            or rt is None
            or not hasattr(rt, "all_gather_ring_streamed")
            or not hasattr(rt, "can_stream_flat_ring_ag")
            or _is_stream_capturing(inp)
            or not inp.is_cuda
            or inp.dtype != torch.bfloat16
            or inp.ndim != 2
            or int(inp.shape[0]) < int(min_shard_rows)
            or not self.supports_sharded(
                inp, inp.numel() * self.world_size, min_bytes=self.sharded_min_bytes
            )
        ):
            return False
        if mxfp8_bf16_dual:
            if not self.supports_streamed_ag_mxfp8_bf16_dual():
                return False
            return bool(
                rt.can_stream_flat_ring_ag(
                    inp.numel(),
                    inp.dtype,
                    cols=int(inp.shape[1]),
                    mxfp8_direct=True,
                    mxfp8_bf16_dual=True,
                )
            )
        return bool(
            rt.can_stream_flat_ring_ag(
                inp.numel(),
                inp.dtype,
                cols=int(inp.shape[1]),
                mxfp8_direct=mxfp8_direct,
            )
        )

    def can_stream_ring_hop_rs(
        self,
        shard_rows: int,
        cols: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
        min_shard_rows: int = 1024,
        compressed: bool | None = None,
    ) -> bool:
        """Whether ``reduce_scatter_ring_streamed`` can overlap chunk production
        with flat-ring RS hops."""
        rt = self.runtime
        if (
            self.disabled
            or rt is None
            or not hasattr(rt, "reduce_scatter_ring_streamed")
            or not hasattr(rt, "can_stream_flat_ring_rs")
            or torch.cuda.is_current_stream_capturing()
            or dtype != torch.bfloat16
            or (device is not None and device != self.device)
            or int(shard_rows) < int(min_shard_rows)
            or int(cols) <= 0
        ):
            return False
        shard_elems = int(shard_rows) * int(cols)
        full_numel = shard_elems * self.world_size
        if not (
            self.sharded_min_bytes > 0
            and self.sharded_min_bytes <= full_numel * 2 <= self.max_numel * 2
            and full_numel % (self.world_size * 8) == 0
        ):
            return False
        return bool(
            rt.can_stream_flat_ring_rs(
                shard_elems,
                dtype,
                cols=int(cols),
                compressed=compressed,
            )
        )

    def all_gather_ring_streamed(
        self,
        inp: torch.Tensor,
        *,
        on_chunk_ready: Callable[..., Any],
        out: torch.Tensor | None = None,
        mxfp8_codes: torch.Tensor | None = None,
        mxfp8_scales: torch.Tensor | None = None,
        bf16_out: torch.Tensor | None = None,
        compressed: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run eager flat-ring streamed all-gather on ``self.stream`` while
        invoking ``on_chunk_ready`` on the caller's compute stream per hop."""
        assert self.runtime is not None
        extra_kwargs: dict[str, Any] = {}
        if bf16_out is not None:
            extra_kwargs["bf16_out"] = bf16_out
        return self.runtime.all_gather_ring_streamed(
            inp,
            plan=self.plan,
            on_chunk_ready=on_chunk_ready,
            comm_stream=self.stream,
            out=out,
            mxfp8_codes=mxfp8_codes,
            mxfp8_scales=mxfp8_scales,
            compressed=compressed,
            **extra_kwargs,
        )

    def reduce_scatter_ring_streamed(
        self,
        out: torch.Tensor,
        *,
        produce_chunk: Callable[[int, torch.Tensor], Any],
        slot_bufs: torch.Tensor | None = None,
        compressed: bool | None = None,
    ) -> torch.Tensor:
        """Run eager flat-ring streamed reduce-scatter on ``self.stream`` while
        invoking ``produce_chunk`` on the caller's compute stream per hop."""
        assert self.runtime is not None
        return self.runtime.reduce_scatter_ring_streamed(
            out,
            plan=self.plan,
            produce_chunk=produce_chunk,
            comm_stream=self.stream,
            slot_bufs=slot_bufs,
            compressed=compressed,
        )

    def supports_ragged_sharded(self) -> bool:
        """Whether the FlashInfer B12X DMA runtime exposes native ragged
        `all_gatherv` and `reduce_scatterv`."""
        return (
            not self.disabled
            and self.runtime is not None
            and hasattr(self.runtime, "all_gatherv")
            and hasattr(self.runtime, "reduce_scatterv")
        )

    def all_gatherv(
        self,
        inp: torch.Tensor,
        shard_bytes: Sequence[int],
        out: torch.Tensor | None = None,
        *,
        compressed: bool | None = None,
    ) -> torch.Tensor:
        """Ragged dim-0 all-gather over FlashInfer CE-DMA."""
        assert self.runtime is not None
        shard_bytes_t = tuple(int(b) for b in shard_bytes)
        if len(shard_bytes_t) != self.world_size or any(
            b < 0 or b % _DMA_BYTE_ALIGN != 0 for b in shard_bytes_t
        ):
            raise ValueError(
                f"PCIe DMA all_gatherv requires {self.world_size} 16-byte "
                f"aligned non-negative shard_bytes, got {shard_bytes_t}"
            )
        total_bytes = sum(shard_bytes_t)
        if out is None:
            if total_bytes % inp.element_size() == 0:
                out = inp.new_empty((total_bytes // inp.element_size(),))
            else:
                out = torch.empty((total_bytes,), dtype=torch.uint8, device=inp.device)
        if (
            out.nbytes != total_bytes
            or not _is_ragged_dma_aligned(inp)
            or not _is_ragged_dma_aligned(out)
        ):
            raise ValueError(
                "PCIe DMA ragged all_gatherv requires 16-byte aligned "
                f"contiguous tensors; got inp=({inp.dtype}, ptr={inp.data_ptr():#x}, "
                f"nbytes={inp.nbytes}), out=({out.dtype}, ptr={out.data_ptr():#x}, "
                f"nbytes={out.nbytes}, expected={total_bytes})"
            )
        extra_kwargs: dict[str, Any] = (
            {"compressed": bool(compressed)}
            if getattr(self, "ag_codec", "") and compressed is not None
            else {}
        )
        return self._run_ragged_sharded(
            lambda: self.runtime.all_gatherv(
                inp,
                shard_bytes=shard_bytes_t,
                plan=self.plan,
                out=out,
                **extra_kwargs,
            ),
            inp,
            out,
        )

    def reduce_scatterv(
        self,
        inp: torch.Tensor,
        shard_elems: Sequence[int],
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Ragged dim-0 BF16 reduce-scatter over FlashInfer CE-DMA."""
        assert self.runtime is not None
        shard_elems_t = tuple(int(n) for n in shard_elems)
        if len(shard_elems_t) != self.world_size or any(n < 0 for n in shard_elems_t):
            raise ValueError(
                f"PCIe DMA reduce_scatterv requires {self.world_size} "
                f"non-negative shard_elems, got {shard_elems_t}"
            )
        total_elems = sum(shard_elems_t)
        if inp.dtype != torch.bfloat16 or inp.numel() != total_elems:
            raise ValueError(
                f"PCIe DMA reduce_scatterv requires bfloat16 input with "
                f"{total_elems} elements, got dtype={inp.dtype}, "
                f"shape={tuple(inp.shape)}"
            )
        if out is None:
            rank = int(getattr(self.runtime, "rank", 0))
            out = inp.new_empty((shard_elems_t[rank],))
        if (
            out.dtype != torch.bfloat16
            or not _is_ragged_dma_aligned(inp)
            or not _is_ragged_dma_aligned(out)
        ):
            raise ValueError(
                "PCIe DMA ragged reduce_scatterv requires 16-byte aligned "
                f"contiguous bfloat16 tensors; got inp=({inp.dtype}, "
                f"ptr={inp.data_ptr():#x}, nbytes={inp.nbytes}), "
                f"out=({out.dtype}, ptr={out.data_ptr():#x}, nbytes={out.nbytes})"
            )
        return self._run_ragged_sharded(
            lambda: self.runtime.reduce_scatterv(
                inp, shard_elems=shard_elems_t, plan=self.plan, out=out
            ),
            inp,
            out,
        )

    def _run_ragged_sharded(
        self,
        invoke: Callable[[], Any],
        inp: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        if _is_stream_capturing(inp):
            current = torch.accelerator.current_stream(self.device)
            if current != self.stream:
                self.stream.wait_stream(current)
                with torch.cuda.stream(self.stream):
                    invoke()
                current.wait_stream(self.stream)
            else:
                invoke()
        else:
            invoke()
        return out

    def _run_sharded(
        self,
        op,
        inp: torch.Tensor,
        out: torch.Tensor,
        *,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        # Eager runs on the caller's stream: under DBO that is the comm stream,
        # which already runs above compute priority. A side stream would need
        # record_stream on every eager hand-off tensor, and with the host
        # running ahead each freed block then waits for the ring, growing the
        # reserved pool by gigabytes. During CUDA graph capture, fork/join onto
        # self.stream (priority=-1, matching all_reduce) without eager
        # record_stream retention so ring kernels inherit high stream priority.
        if (
            inp.dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or not _is_dma_pointer_aligned(inp)
            or not _is_dma_pointer_aligned(out)
        ):
            raise ValueError(
                "PCIe DMA sharded collective requires 16-byte aligned contiguous "
                f"bfloat16 tensors; got inp=({inp.dtype}, ptr={inp.data_ptr():#x}, "
                f"nbytes={inp.nbytes}), out=({out.dtype}, ptr={out.data_ptr():#x}, "
                f"nbytes={out.nbytes})"
            )
        kw = extra_kwargs or {}

        def _invoke() -> None:
            if getattr(self, "_disable_sharded_eager_replay", False):
                op(inp, plan=self.plan, out=out, use_eager_replay=False, **kw)
                return
            try:
                op(inp, plan=self.plan, out=out, **kw)
            except RuntimeError as exc:
                if not _is_retargeted_replay_error(exc):
                    raise
                if getattr(self.runtime, "eager_epoch_enabled", False):
                    logger.error(
                        "PCIe DMA ring retargeted graph replay failed while "
                        "eager_epoch is enabled (%s); refusing single-rank "
                        "fallback to native eager launches to avoid cross-rank "
                        "bank deadlock.",
                        exc,
                    )
                    raise
                logger.warning_once(
                    "PCIe DMA ring retargeted graph replay failed (%s); "
                    "disabling sharded eager replay and falling back to native "
                    "DMA ring launches.",
                    exc,
                )
                self._disable_sharded_eager_replay = True
                op(inp, plan=self.plan, out=out, use_eager_replay=False, **kw)

        if _is_stream_capturing(inp):
            current = torch.accelerator.current_stream(self.device)
            if current != self.stream:
                self.stream.wait_stream(current)
                with torch.cuda.stream(self.stream):
                    _invoke()
                current.wait_stream(self.stream)
            else:
                _invoke()
        else:
            _invoke()
        return out

    def should_use_eager_replay(self, inp: torch.Tensor) -> bool:
        return inp.numel() in self._small_replay_numels

    def destroy(self) -> None:
        _unregister_active_dma_ring(self)
        if self.runtime is not None:
            self.stream.synchronize()
            self.runtime.close()
            self.prepared.close()
            self.session.close()
            self.runtime = None
        self.disabled = True


def warmup_pcie_dma_ring(worker: "Worker") -> None:
    """Calibrate owned PCIe DMA rings (TP, and single-node TP=1 DP) against
    NCCL at the model's hidden width, before CUDA graph capture and before the
    PCIe IPC envelopes, which time against it."""
    from vllm.distributed import parallel_state
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        flashinfer_autotune_root,
    )

    config = worker.vllm_config
    row_numel = config.model_config.get_hidden_size()
    base_max_rows = config.scheduler_config.max_num_batched_tokens
    tune_dir: Path | None = None
    calibrated_rings: set[int] = set()
    for group_kind, getter in (
        ("tp", parallel_state.get_tp_group),
        ("dp", parallel_state.get_dp_group),
    ):
        try:
            group = getter()
        except AssertionError:
            continue
        if group is None:
            continue
        communicator = group.device_communicator
        ring = getattr(communicator, "pcie_dma_ring", None)
        pynccl_comm = getattr(communicator, "pynccl_comm", None)
        if (
            ring is None
            or ring.disabled
            or not getattr(communicator, "_owns_pcie_dma_ring", False)
            or id(ring) in calibrated_rings
            or pynccl_comm is None
            or pynccl_comm.disabled
        ):
            continue
        if tune_dir is None:
            tune_dir = flashinfer_autotune_root() / "pcie_ipc"
            tune_dir.mkdir(parents=True, exist_ok=True)
        ranks = "-".join(str(rank) for rank in group.ranks)
        max_rows = (
            base_max_rows * group.world_size if group_kind == "dp" else base_max_rows
        )
        ring.calibrate(
            pynccl_comm,
            group.cpu_group,
            group.rank_in_group,
            tune_dir / f"pcie_dma_ring_{group_kind}_{ranks}.json",
            row_numel=row_numel,
            max_rows=max_rows,
        )
        calibrated_rings.add(id(ring))
