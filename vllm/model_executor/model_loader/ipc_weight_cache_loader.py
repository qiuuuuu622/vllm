# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map post-processed weights from a local daemon's pluggable sharing backend."""

import bisect
import contextlib
import dataclasses
import socket
import threading
import time
from collections.abc import Callable, Iterable
from copy import copy
from typing import TypeVar

import torch
import torch.nn as nn

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import (
    build_model_from_processed_weights,
    get_draft_load_config,
)
from vllm.model_executor.models.interfaces import get_mixture_of_experts_model
from vllm.preload.ipc_backends import IPC_BACKENDS
from vllm.preload.ipc_backends.base import StorageRecord, rebuild_entries, record_bytes
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.protocol import (
    CacheConfigMismatchError,
    WeightCacheKey,
    WeightCacheState,
    WeightCacheUnavailableError,
    check_weight_cache_loader_support,
    get_current_device_uuid,
    get_socket_path,
    verify_socket_owner,
)
from vllm.preload.utils import (
    build_weight_cache_key,
    is_draft_model_cacheable,
    record_external_weight_charge,
    record_external_weight_fallback,
)
from vllm.preload.weight_seed.utils import rebuild_tensors
from vllm.tracing import instrument
from vllm.utils.mem_utils import format_gib

logger = init_logger(__name__)

_CONNECT_TIMEOUT_S = 5.0
_STATE_TIMEOUT_S = 300.0
_STARTUP_RETRY_INTERVAL_S = 0.5

_T = TypeVar("_T")


def _requires_eplb_cow(vllm_config: VllmConfig) -> bool:
    """Whether dynamic EPLB can mutate routed-expert weights in place."""
    parallel_config = vllm_config.parallel_config
    if not parallel_config.enable_eplb:
        return False
    return bool(
        parallel_config.eplb_config.rebalance or parallel_config.enable_elastic_ep
    )


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int] | None:
    """Half-open `[lo, hi)` virtual-address byte span covering all elements."""
    if tensor.numel() == 0:
        return None
    base = tensor.data_ptr()
    if base == 0:
        return None
    elem_size = tensor.element_size()
    min_elem = 0
    max_elem = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size <= 1 or stride == 0:
            continue
        delta = (size - 1) * stride
        if delta < 0:
            min_elem += delta
        else:
            max_elem += delta
    return (base + min_elem * elem_size, base + (max_elem + 1) * elem_size)


def _merge_intervals(
    intervals: Iterable[tuple[int, int]], *, merge_touching: bool = False
) -> list[tuple[int, int]]:
    sorted_iv = sorted(intervals)
    if not sorted_iv:
        return []
    merged = [sorted_iv[0]]
    for lo, hi in sorted_iv[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi if merge_touching else lo < prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _overlaps_any(
    byte_range: tuple[int, int], sorted_intervals: list[tuple[int, int]]
) -> bool:
    if not sorted_intervals:
        return False
    lo, hi = byte_range
    idx = bisect.bisect_left(sorted_intervals, (lo, hi))
    if idx > 0 and sorted_intervals[idx - 1][1] > lo:
        return True
    return idx < len(sorted_intervals) and sorted_intervals[idx][0] < hi


def _shared_storage_ranges(
    storages: Iterable[StorageRecord],
) -> list[tuple[int, int]]:
    return _merge_intervals(
        (
            record.storage.data_ptr(),
            record.storage.data_ptr() + record.storage.nbytes(),
        )
        for record in storages
        if record.storage.nbytes() > 0 and record.storage.data_ptr() != 0
    )


def _clone_preserving_layout(tensor: torch.Tensor) -> torch.Tensor:
    """Clone a tensor while preserving exact shape, stride, dtype, and device."""
    if tensor.numel() == 0 or tensor.is_contiguous():
        return tensor.clone()
    byte_range = _tensor_byte_range(tensor)
    assert byte_range is not None
    src_storage = tensor.untyped_storage()
    storage_base = src_storage.data_ptr()
    iv_lo, iv_hi = byte_range
    src_bytes = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        src_storage, iv_lo - storage_base, (iv_hi - iv_lo,), (1,)
    )
    dst_bytes = src_bytes.clone()
    rel_bytes = tensor.data_ptr() - iv_lo
    return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
        dst_bytes.untyped_storage(),
        rel_bytes // tensor.element_size(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )


def _cow_clone_eplb_expert_weights(
    model: nn.Module,
    shared_ranges: list[tuple[int, int]],
) -> tuple[int, int]:
    """Copy-on-write clone ONLY EPLB-mutable routed-expert weights into private HBM.

    Static weights (attention, norms, embeddings, router, shared experts,
    lm_head) remain zero-copy mapped to the daemon's shared IPC/VMM slabs, even
    when packed into the same VMM allocation as routed-expert weights.
    """
    if not shared_ranges:
        return 0, 0
    moe_model = get_mixture_of_experts_model(model)
    if moe_model is None:
        return 0, 0

    expert_ranges: list[tuple[int, int]] = []
    for layer in moe_model.moe_layers:
        for weight in layer.get_expert_weights():
            byte_range = _tensor_byte_range(weight)
            if byte_range is not None and _overlaps_any(byte_range, shared_ranges):
                expert_ranges.append(byte_range)
    if not expert_ranges:
        return 0, 0
    merged_expert_ranges = _merge_intervals(expert_ranges, merge_touching=False)

    matched_tensors: dict[int, torch.Tensor] = {}
    bindings: dict[int, list[tuple[nn.Module, str, bool]]] = {}
    for _, module in model.named_modules(remove_duplicate=False):
        for leaf, param in list(module._parameters.items()):
            if param is None:
                continue
            byte_range = _tensor_byte_range(param)
            if (
                byte_range is not None
                and _overlaps_any(byte_range, merged_expert_ranges)
                and _overlaps_any(byte_range, shared_ranges)
            ):
                tid = id(param)
                matched_tensors[tid] = param
                bindings.setdefault(tid, []).append((module, leaf, True))
        for leaf, buf in list(module._buffers.items()):
            if buf is None:
                continue
            byte_range = _tensor_byte_range(buf)
            if (
                byte_range is not None
                and _overlaps_any(byte_range, merged_expert_ranges)
                and _overlaps_any(byte_range, shared_ranges)
            ):
                tid = id(buf)
                matched_tensors[tid] = buf
                bindings.setdefault(tid, []).append((module, leaf, False))

    if not matched_tensors:
        return 0, 0

    by_storage: dict[int, list[tuple[int, int, int, torch.Tensor]]] = {}
    for tid, tensor in matched_tensors.items():
        byte_range = _tensor_byte_range(tensor)
        assert byte_range is not None
        storage_ptr = tensor.untyped_storage().data_ptr()
        by_storage.setdefault(storage_ptr, []).append(
            (byte_range[0], byte_range[1], tid, tensor)
        )

    cloned_tensors = 0
    cloned_bytes = 0
    for items in by_storage.values():
        items.sort(key=lambda item: (item[0], item[1]))
        groups: list[list[tuple[int, int, int, torch.Tensor]]] = []
        cur_group: list[tuple[int, int, int, torch.Tensor]] = []
        cur_hi = -1
        for item in items:
            lo, hi, _, _ = item
            if not cur_group:
                cur_group = [item]
                cur_hi = hi
            elif lo < cur_hi:
                cur_group.append(item)
                cur_hi = max(cur_hi, hi)
            else:
                groups.append(cur_group)
                cur_group = [item]
                cur_hi = hi
        if cur_group:
            groups.append(cur_group)

        for group in groups:
            rep_tensor = group[0][3]
            src_storage = rep_tensor.untyped_storage()
            storage_base = src_storage.data_ptr()
            storage_end = storage_base + src_storage.nbytes()
            iv_lo = min(lo for lo, _, _, _ in group)
            iv_hi = max(hi for _, hi, _, _ in group)
            # Cover any padded EPLB view (e.g. DeepGemm SM90 block scales whose
            # as_strided view spans trailing per-expert padding).
            for e_lo, e_hi in merged_expert_ranges:
                if e_lo < iv_hi and iv_lo < e_hi:
                    iv_lo = max(storage_base, min(iv_lo, e_lo))
                    iv_hi = min(storage_end, max(iv_hi, e_hi))

            iv_offset = iv_lo - storage_base
            iv_nbytes = iv_hi - iv_lo
            src_bytes = torch.empty(
                0, dtype=torch.uint8, device=rep_tensor.device
            ).set_(src_storage, iv_offset, (iv_nbytes,), (1,))
            dst_bytes = src_bytes.clone()
            dst_storage = dst_bytes.untyped_storage()
            cloned_bytes += iv_nbytes

            for _, _, tid, tensor in group:
                rel_bytes = tensor.data_ptr() - iv_lo
                elem_size = tensor.element_size()
                if rel_bytes >= 0 and rel_bytes % elem_size == 0:
                    cloned = torch.empty(
                        0, dtype=tensor.dtype, device=tensor.device
                    ).set_(
                        dst_storage,
                        rel_bytes // elem_size,
                        tuple(tensor.shape),
                        tuple(tensor.stride()),
                    )
                else:
                    cloned = _clone_preserving_layout(tensor)
                    cloned_bytes += cloned.numel() * cloned.element_size()

                if isinstance(tensor, nn.Parameter):
                    tensor.data = cloned
                else:
                    for module, leaf, is_param in bindings[tid]:
                        if not is_param:
                            module._buffers[leaf] = cloned
                cloned_tensors += 1

    return cloned_tensors, cloned_bytes


def _verify_no_shared_expert_weights(
    model: nn.Module, shared_ranges: list[tuple[int, int]]
) -> None:
    """Fail loudly if any EPLB-managed expert weight still aliases a shared slab."""
    if not shared_ranges:
        return
    moe_model = get_mixture_of_experts_model(model)
    if moe_model is None:
        return
    for layer_idx, layer in enumerate(moe_model.moe_layers):
        for weight_idx, weight in enumerate(layer.get_expert_weights()):
            byte_range = _tensor_byte_range(weight)
            if byte_range is not None and _overlaps_any(byte_range, shared_ranges):
                raise RuntimeError(
                    f"EPLB expert weight (layer {layer_idx}, tensor {weight_idx}, "
                    f"shape={tuple(weight.shape)}, dtype={weight.dtype}) still "
                    "aliases a shared IPC/VMM weight-cache slab after CoW clone."
                )


class IpcWeightCacheLoader(BaseModelLoader):
    """Map cached weights from the local preload daemon into an engine via IPC.

    The model is initialized on the meta device and receives the daemon's
    post-processed tensors. Post-load hooks can recreate process-local state
    such as accelerator views over shared pinned CPU weights.

    Extra config keys (via --model-loader-extra-config):

    - socket_path: explicit daemon socket path. Defaults to a per-GPU path
      derived from the physical GPU uuid and the cache role (target/draft).
    - socket_dir: directory containing the daemon sockets.
    - fallback: fall back to disk loading when fetching state fails because the
      daemon is unavailable or the fingerprints mismatch (default: True).
    - connect_timeout_s: socket connect timeout (default: 5.0).
    - state_timeout_s: timeout for the weight-transfer request (default: 300.0).

    The weights live in externally held backend allocations, so sleep mode
    (CuMemAllocator weight offloading) must not be used with this loader. If
    the daemon exits, the CUDA driver keeps the mapped weights alive until the
    engine exits, so the engine keeps serving; the loader watches the daemon
    and warns since a restarted daemon then holds a second copy of the weights
    on the GPU.
    """

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        extra_config = copy(load_config.model_loader_extra_config or {})
        self.socket_path: str | None = extra_config.pop("socket_path", None)
        self.socket_dir: str | None = extra_config.pop("socket_dir", None)
        # Internal: set by the engine when routing a speculative draft to the
        # daemon's draft group.
        self.is_draft = bool(extra_config.pop("is_draft", False))
        if self.is_draft and self.socket_path is not None:
            raise ValueError(
                "socket_path cannot be combined with the draft weight cache role; "
                "use socket_dir so the target and draft sockets are derived "
                "independently"
            )
        self.fallback: bool = extra_config.pop("fallback", True)
        self.connect_timeout_s: float = float(
            extra_config.pop("connect_timeout_s", _CONNECT_TIMEOUT_S)
        )
        self.state_timeout_s: float = float(
            extra_config.pop("state_timeout_s", _STATE_TIMEOUT_S)
        )
        if extra_config:
            raise ValueError(
                f"Unexpected extra config keys for load format "
                f"{load_config.load_format}: {sorted(extra_config)}"
            )

    def get_external_weight_memory(self, vllm_config: VllmConfig) -> int:
        total = self._daemon_memory()
        # The engine runs the draft model only on the last pipeline stage.
        if (
            is_draft_model_cacheable(vllm_config.speculative_config)
            and get_pp_group().is_last_rank
        ):
            # The draft group is queried with the same config the engine
            # would load the draft with.
            draft_config = get_draft_load_config(vllm_config)
            if draft_config.load_format == "ipc_cache":
                draft_loader = IpcWeightCacheLoader(draft_config)
                # An explicit draft_load_config without is_draft would resolve
                # back to the target socket and double-count it.
                if draft_loader.is_draft:
                    total += draft_loader._daemon_memory()
        return total

    def _daemon_memory(self) -> int:
        if not self.fallback:
            # The loader waits for the daemon at load time, so the weights
            # will be zero-copy mapped for sure; mirror that wait here since
            # returning 0 would over-grant the memory budget.
            return self._with_startup_wait(self._query_daemon_memory)
        # An unreachable daemon means a disk load, i.e. nothing external.
        try:
            return self._query_daemon_memory()
        except (WeightCacheUnavailableError, ConnectionError, OSError) as e:
            logger.warning(
                "Cannot query weight cache daemon memory (%s); "
                "assuming the weights are not externally held",
                e,
            )
            return 0

    def _query_daemon_memory(self) -> int:
        with self._connect(self.connect_timeout_s) as conn:
            send_msg(conn, {"cmd": "get_memory"})
            response = recv_msg(conn)
        if response.get("status") != "ok":
            raise WeightCacheUnavailableError(
                f"Weight cache daemon rejected the memory query: {response['message']}"
            )
        memory_bytes = int(response["memory_bytes"])
        record_external_weight_charge(self._resolve_socket_path(), memory_bytes)
        return memory_bytes

    def download_model(self, model_config: ModelConfig) -> None:
        DefaultModelLoader(self._fallback_load_config()).download_model(model_config)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError(
            "Standalone weight reload is not supported for load format 'ipc_cache'"
        )

    @instrument(span_name="Load model")
    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        # An unsupported platform or role is a permanent misconfiguration
        # rather than a transient daemon outage, so it is raised even when
        # fallback is on.
        check_weight_cache_loader_support(
            vllm_config, model_config, is_draft=self.is_draft
        )
        try:
            state = self._fetch_state(vllm_config, model_config)
        except (WeightCacheUnavailableError, CacheConfigMismatchError) as e:
            if not self.fallback:
                raise
            logger.warning(
                "Weight cache unusable (%s); falling back to disk loading", e
            )
            model = self._fallback_load(vllm_config, model_config, prefix)
            record_external_weight_fallback(self._resolve_socket_path())
            return model
        model = self._build_model(vllm_config, model_config, prefix, state)
        self._watch_daemon()
        logger.info(
            "Mapped %d tensors from the weight cache daemon via zero-copy sharing",
            len(state.manifest["tensors"]),
        )
        return model

    def _build_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
        state: WeightCacheState,
    ) -> nn.Module:
        tensors = self._rebuild_storages(state)
        needs_cow = _requires_eplb_cow(vllm_config)
        shared_ranges = _shared_storage_ranges(state.storages) if needs_cow else []
        cow_stats = [0, 0]
        cow_start = time.perf_counter()

        def _pre_process_cow(model: nn.Module) -> None:
            n_tensors, n_bytes = _cow_clone_eplb_expert_weights(model, shared_ranges)
            cow_stats[0] += n_tensors
            cow_stats[1] += n_bytes

        model = build_model_from_processed_weights(
            vllm_config,
            model_config,
            prefix,
            tensors,
            state.manifest,
            aliases=state.aliases,
            attrs=state.attrs,
            load_config=self.load_config,
            before_process_weights=_pre_process_cow if needs_cow else None,
        )
        if needs_cow:
            # Safety pass for any expert weights exposed during
            # process_weights_after_loading, followed by a hard aliasing check.
            n_tensors, n_bytes = _cow_clone_eplb_expert_weights(model, shared_ranges)
            cow_stats[0] += n_tensors
            cow_stats[1] += n_bytes
            _verify_no_shared_expert_weights(model, shared_ranges)
            if cow_stats[0]:
                logger.info(
                    "EPLB CoW cloned %d routed-expert tensors (%s GiB) into "
                    "private HBM in %.1f ms; static weights remain zero-copy shared",
                    cow_stats[0],
                    format_gib(cow_stats[1]),
                    (time.perf_counter() - cow_start) * 1000.0,
                )
        return model

    def _rebuild_storages(self, state: WeightCacheState) -> dict[str, torch.Tensor]:
        """Rebuild manifest tensors from one imported buffer per storage."""
        buffers = [
            record_bytes(record, storage["nbytes"])
            for record, storage in zip(
                state.storages, state.manifest["storages"], strict=True
            )
        ]
        return rebuild_tensors(state.manifest, buffers)

    def _fetch_state(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
    ) -> WeightCacheState:
        cache_key = build_weight_cache_key(
            vllm_config, model_config, is_draft=self.is_draft
        )
        return self._request_state(cache_key)

    def _with_startup_wait(self, op: Callable[[], _T]) -> _T:
        """Retry op until the daemon answers or the state timeout elapses;
        the daemon may still be loading the model when the engine starts."""
        deadline = time.monotonic() + self.state_timeout_s
        while True:
            try:
                return op()
            except (WeightCacheUnavailableError, ConnectionError, OSError) as e:
                if time.monotonic() >= deadline:
                    raise WeightCacheUnavailableError(
                        "Weight cache daemon did not become ready within "
                        f"{self.state_timeout_s:.1f}s: {e}"
                    ) from e
                logger.info_once(
                    "Waiting up to %.1fs for the weight cache daemon to start",
                    self.state_timeout_s,
                )
                time.sleep(
                    max(
                        0.0,
                        min(_STARTUP_RETRY_INTERVAL_S, deadline - time.monotonic()),
                    )
                )

    def _request_state(self, cache_key: WeightCacheKey) -> WeightCacheState:
        if self.fallback:
            return self._request_state_once(cache_key)
        return self._with_startup_wait(lambda: self._request_state_once(cache_key))

    def _request_state_once(self, cache_key: WeightCacheKey) -> WeightCacheState:
        with self._connect(self.state_timeout_s) as conn:
            send_msg(conn, {"cmd": "get_state", "cache_key": cache_key})
            response = recv_msg(conn)
        status = response.get("status")
        if status == "mismatch":
            raise CacheConfigMismatchError(
                f"WeightCacheKey mismatch on fields: {response['fields']}"
            )
        if status != "ok":
            raise WeightCacheUnavailableError(
                f"Weight cache daemon error: {response['message']}"
            )
        self._check_gpu_uuid(response["gpu_uuid"])
        backend = response.get("backend")
        if backend not in IPC_BACKENDS:
            raise CacheConfigMismatchError(
                f"weight_cache_backend mismatch: unsupported backend {backend!r}"
            )
        device_index = torch.accelerator.current_device_index()
        try:
            records = rebuild_entries(response["storages"], device_index)
        except (OSError, ValueError) as e:
            raise WeightCacheUnavailableError(str(e)) from e
        return WeightCacheState(
            manifest=response["manifest"],
            storages=records,
            aliases=response["aliases"],
            attrs=response["attrs"],
        )

    def _connect(self, timeout: float) -> socket.socket:
        socket_path = self._resolve_socket_path()
        # The auto-derived per-user directory is locked to 0700 and checked
        # strictly. When the operator explicitly configures a path they own the
        # trust decision, so only ownership/symlink safety is enforced.
        strict_perms = self.socket_path is None and self.socket_dir is None
        try:
            verify_socket_owner(socket_path, strict_perms=strict_perms)
        except OSError as e:
            raise WeightCacheUnavailableError(
                f"Weight cache socket {socket_path} is unavailable: {e}"
            ) from e
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(socket_path)
        except OSError as e:
            sock.close()
            raise WeightCacheUnavailableError(
                f"Cannot connect to weight cache daemon at {socket_path}: {e}"
            ) from e
        return sock

    def _resolve_socket_path(self) -> str:
        if self.socket_path is not None:
            return self.socket_path
        return get_socket_path(
            get_current_device_uuid(),
            self.socket_dir,
            is_draft=self.is_draft,
        )

    def _check_gpu_uuid(self, daemon_uuid: str) -> None:
        local_uuid = get_current_device_uuid()
        if daemon_uuid != local_uuid:
            raise CacheConfigMismatchError(
                f"Daemon GPU {daemon_uuid} != engine GPU {local_uuid}; "
                "check the socket path / GPU mapping"
            )

    def _watch_daemon(self) -> threading.Thread | None:
        """Watch for the exit of the daemon serving the zero-copy weights.

        The daemon holds the watch connection open for its lifetime, so the
        connection closes exactly when that daemon instance exits; a daemon
        restarted on the same socket does not mask the loss.
        """
        socket_path = self._resolve_socket_path()
        try:
            conn = self._connect(self.connect_timeout_s)
        except WeightCacheUnavailableError as e:
            logger.warning("Cannot watch the weight cache daemon: %s", e)
            return None
        try:
            send_msg(conn, {"cmd": "watch"})
            response = recv_msg(conn)
            if response.get("status") != "ok":
                raise WeightCacheUnavailableError(response["message"])
        except Exception as e:
            # Best effort: the weights are already mapped, so a failed watch
            # must not send load_model down the disk fallback.
            conn.close()
            logger.warning(
                "Cannot watch the weight cache daemon at %s: %s", socket_path, e
            )
            return None
        conn.settimeout(None)
        thread = threading.Thread(
            target=self._wait_for_daemon_exit,
            args=(conn, socket_path),
            daemon=True,
            name="WeightCacheDaemonWatch",
        )
        thread.start()
        return thread

    def _wait_for_daemon_exit(self, conn: socket.socket, socket_path: str) -> None:
        with conn, contextlib.suppress(OSError):
            # The daemon never writes on a watch connection; recv returns
            # b"" once it exits.
            while conn.recv(1):
                pass
        logger.warning(
            "Weight cache daemon at %s exited. This engine keeps serving: the "
            "CUDA driver keeps its mapped weights alive until the engine exits. "
            "A restarted daemon holds a second copy of the weights on this GPU, "
            "and engine restarts miss the cache until a daemon serves again.",
            socket_path,
        )

    def _fallback_load_config(self) -> LoadConfig:
        # DefaultModelLoader must not see load_format="ipc_cache" or the ipc
        # extra config keys.
        return dataclasses.replace(
            self.load_config,
            load_format="auto",
            model_loader_extra_config={},
        )

    def _fallback_load(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str
    ) -> nn.Module:
        loader = DefaultModelLoader(self._fallback_load_config())
        return loader.load_model(
            vllm_config=vllm_config, model_config=model_config, prefix=prefix
        )
