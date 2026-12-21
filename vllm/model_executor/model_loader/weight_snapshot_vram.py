# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-copy GPU-resident weight snapshots backed by CUDA VMM POSIX FDs.

Works alongside the standalone `vram_weight_holder` daemon:
- Warm hit: zero-copy maps pre-sharded, post-processed weights directly from
  persistent GPU VRAM via `cuMemImportFromShareableHandle` + `cuMemMap`
  (`PROT_READ` by default) and builds the model on `meta` (<0.2s, 0 extra VRAM).
- Cold miss: evicts any stale slab for `(gpu, role)` *before* loading from disk,
  drops temporary model wrappers once post-processed, streams unique storages in
  ascending `data_ptr` order into incremental 2 GiB VMM chunks (configurable via
  `VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB`) while releasing each freed PyTorch/CuMem
  segment immediately (bounding peak overhead to ~chunk_size instead of 2x model
  weights), commits the slab, flips access to `PROT_READ`, and rebuilds the
  model through the exact warm-hit path (dynamically restoring any `chunk_sizes`
  list, including legacy 256 MiB slabs already held by a running daemon).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import mmap
import os
import sys
import tempfile
import time
import weakref
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.distributed import ReduceOp

import vllm.envs as envs
from vllm.config import ModelConfig, VllmConfig
from vllm.device_allocator import release_mem_allocator_cached_memory
from vllm.distributed.parallel_state import get_tp_group, get_world_group
from vllm.distributed.utils import all_reduce_int
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import (
    BaseModelLoader,
    bind_model_loader,
)
from vllm.model_executor.model_loader.ipc_weight_cache_loader import (
    _cow_clone_eplb_expert_weights,
    _requires_eplb_cow,
    _verify_no_shared_expert_weights,
)
from vllm.model_executor.model_loader.utils import build_model_from_processed_weights
from vllm.model_executor.model_loader.vram_weight_holder import (
    MAX_CHUNK_BYTES,
    MIN_CHUNK_BYTES,
    PackedStoragePlan,
    VramHolderClient,
    close_fds_quietly,
    dup_cloexec,
    plan_storage_layout,
)
from vllm.model_executor.model_loader.weight_snapshot_key import (
    identity_key,
    orthogonal_env_normalized_identity,
    snapshot_identity,
)
from vllm.model_executor.model_loader.weight_snapshot_state import (
    _iter_attrs,
    restore_scales,
)
from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import storage_bytes
from vllm.preload.protocol import UnsupportedQuantForIPCError, check_ipc_quant_support
from vllm.preload.utils import (
    collect_tensors,
    export_model_attrs,
    record_external_weight_charge,
    record_external_weight_eviction,
)
from vllm.preload.weight_seed.utils import build_manifest, rebuild_tensors
from vllm.utils.mem_utils import format_gib
from vllm.utils.vmm_driver import VmmDriver, get_vmm_driver

logger = init_logger(__name__)

VRAM_SNAPSHOT_SCHEMA = 1
_CONNECT_TIMEOUT_S = 10.0
_TRANSFER_TIMEOUT_S = 600.0
_STATIC_EPLB_STEP_INTERVAL_THRESHOLD = 100_000


def _vram_chunk_bytes() -> int:
    mb = envs.VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB
    return max(MIN_CHUNK_BYTES, min(mb << 20, MAX_CHUNK_BYTES))


def _vram_ignore_code_hash() -> bool:
    """Whether VRAM slab lookup matches on weight-shaping `norm_identity`.

    Defaults to `True` for GPU-resident VRAM slabs so unrelated Python edits in
    `vllm` never evict and cold-reload a populated multi-hundred-GiB weight
    slab; set `VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH=0` for strict code-hash
    matching.
    """
    raw = os.environ.get("VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _charge_key(socket_path: str, gpu_key: str, role: str) -> str:
    return f"vram_snapshot:{socket_path}:{gpu_key}:{role}"


def _current_gpu_identity() -> tuple[str | None, int]:
    device_index = torch.accelerator.current_device_index()
    gpu_uuid: str | None = None
    with contextlib.suppress(Exception):
        gpu_uuid = current_platform.get_device_uuid(device_index)
    return gpu_uuid, device_index


def _collect_scales(model: nn.Module) -> dict[str, dict[str, float]]:
    scales: dict[str, dict[str, float]] = {}
    for name, module in model.named_modules():
        for attr, value in _iter_attrs(module):
            if attr.endswith("_scale_float") and isinstance(value, float):
                scales.setdefault(name, {})[attr] = value
    return scales


class VramMappedSlab:
    """Single contiguous CUDA VMM virtual-address reservation over chunk handles.

    Exposes `__cuda_array_interface__` as a 1-D `uint8` byte buffer. PyTorch's
    `torch.as_tensor(slab, device=...)` retains a strong Python reference to
    `self` inside the underlying `UntypedStorage`, keeping the VMM mapping alive
    for as long as any parameter/buffer view exists and cleanly unmapping and
    releasing all driver handles on GC.
    """

    def __init__(
        self,
        aligned_total_bytes: int,
        device_index: int,
        *,
        driver: VmmDriver | None = None,
        read_only: bool = False,
    ) -> None:
        if aligned_total_bytes <= 0:
            raise ValueError(
                f"aligned_total_bytes must be positive, got {aligned_total_bytes}"
            )
        self.device_index = device_index
        self.aligned_total_bytes = aligned_total_bytes
        self.read_only = read_only
        self._driver: VmmDriver = driver or get_vmm_driver()
        self._driver.ensure_context(device_index)
        self.base_ptr: int = self._driver.reserve(aligned_total_bytes)
        # Each entry is (imported_handle, va_offset, chunk_size).
        self._chunks: list[tuple[int, int, int]] = []
        self._closed = False

    @classmethod
    def from_fds(
        cls,
        fds: Sequence[int],
        chunk_sizes: Sequence[int],
        device_index: int,
        *,
        read_only: bool = True,
        driver: VmmDriver | None = None,
    ) -> VramMappedSlab:
        """Import and map a complete list of POSIX chunk FDs into one VA range.

        Takes ownership of `fds` and closes every FD once imported (or on error).
        """
        if len(fds) != len(chunk_sizes):
            close_fds_quietly(fds)
            raise ValueError(
                f"Chunk FD count ({len(fds)}) != chunk_sizes count ({len(chunk_sizes)})"
            )
        total = sum(chunk_sizes)
        remaining = list(fds)
        slab: VramMappedSlab | None = None
        try:
            slab = cls(total, device_index, driver=driver, read_only=read_only)
            offset = 0
            for idx, (fd, size) in enumerate(zip(fds, chunk_sizes, strict=True)):
                slab._import_and_map_raw(offset, size, fd)
                remaining[idx] = -1
                offset += size
            slab._driver.set_access(
                slab.base_ptr,
                slab.aligned_total_bytes,
                device_index,
                read_only=read_only,
            )
            torch.accelerator.synchronize(device_index)
            return slab
        except BaseException:
            close_fds_quietly(remaining)
            if slab is not None:
                with contextlib.suppress(BaseException):
                    slab.close()
            raise

    def _import_and_map_raw(self, offset: int, size: int, fd: int) -> None:
        self._driver.ensure_context(self.device_index)
        try:
            handle = self._driver.import_fd(fd)
        finally:
            close_fds_quietly([fd])
        try:
            self._driver.map(self.base_ptr + offset, size, handle)
        except BaseException:
            with contextlib.suppress(Exception):
                self._driver.release(handle)
            raise
        self._chunks.append((handle, offset, size))

    def map_writable_chunk(self, offset: int, size: int, fd: int) -> None:
        """Import and map one chunk `PROT_READWRITE` for incremental cold copy.

        Takes ownership of `fd` and closes it immediately after import.
        """
        if offset < 0 or offset + size > self.aligned_total_bytes:
            close_fds_quietly([fd])
            raise ValueError(
                f"Chunk [{offset}, {offset + size}) exceeds slab size "
                f"{self.aligned_total_bytes}"
            )
        self._import_and_map_raw(offset, size, fd)
        self._driver.set_access(
            self.base_ptr + offset,
            size,
            self.device_index,
            read_only=False,
        )

    def set_read_only(self) -> None:
        """Flip the entire mapped virtual address range to `PROT_READ`."""
        self._driver.ensure_context(self.device_index)
        self._driver.set_access(
            self.base_ptr,
            self.aligned_total_bytes,
            self.device_index,
            read_only=True,
        )
        self.read_only = True

    @property
    def byte_range(self) -> tuple[int, int]:
        return (self.base_ptr, self.base_ptr + self.aligned_total_bytes)

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        return {
            "shape": (self.aligned_total_bytes,),
            "typestr": "|u1",
            "data": (self.base_ptr, False),
            "version": 3,
        }

    def as_uint8_tensor(self) -> torch.Tensor:
        """Zero-copy 1-D `uint8` tensor over the contiguous VMM VA range."""
        # Always specify the concrete device index; index-less "cuda" copies.
        device_type = current_platform.device_type or "cuda"
        return torch.as_tensor(
            self,
            device=torch.device(device_type, self.device_index),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._chunks and not self.base_ptr:
            return
        with contextlib.suppress(Exception):
            self._driver.ensure_context(self.device_index)
        if self._chunks:
            with contextlib.suppress(Exception):
                torch.accelerator.synchronize(self.device_index)
        for handle, offset, size in reversed(self._chunks):
            with contextlib.suppress(Exception):
                self._driver.unmap(self.base_ptr + offset, size)
            with contextlib.suppress(Exception):
                self._driver.release(handle)
        self._chunks.clear()
        if self.base_ptr:
            ptr, self.base_ptr = self.base_ptr, 0
            with contextlib.suppress(Exception):
                self._driver.free_reserved(ptr, self.aligned_total_bytes)

    def __del__(self, _is_finalizing: Any = sys.is_finalizing) -> None:
        if _is_finalizing is None or _is_finalizing():
            return
        with contextlib.suppress(Exception):
            self.close()


def _create_memfd(nbytes: int, name: str = "vllm_vram_snap_cpu") -> int:
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create(name, getattr(os, "MFD_CLOEXEC", 0))
        try:
            os.ftruncate(fd, nbytes)
            return fd
        except BaseException:
            close_fds_quietly([fd])
            raise
    with tempfile.TemporaryFile() as tmp:
        tmp.truncate(nbytes)
        return dup_cloexec(tmp.fileno())


def _pack_cpu_storages_to_memfd(
    plan: PackedStoragePlan,
    source_storages: list[torch.UntypedStorage | None],
) -> int | None:
    if plan.total_cpu_bytes <= 0:
        return None
    fd = _create_memfd(plan.total_cpu_bytes)
    try:
        with mmap.mmap(fd, plan.total_cpu_bytes) as mm:
            dst = torch.frombuffer(mm, dtype=torch.uint8)
            for idx in plan.cpu_order:
                src = source_storages[idx]
                assert src is not None
                off = plan.cpu_offsets[idx]
                nbytes = src.nbytes()
                dst[off : off + nbytes].copy_(storage_bytes(src))
                source_storages[idx] = None
            del dst
        return fd
    except BaseException:
        close_fds_quietly([fd])
        raise


def _unregister_cpu_memfd(runtime: Any, mapping: mmap.mmap) -> None:
    with contextlib.suppress(Exception):
        runtime.unregister_host(ctypes.addressof(ctypes.c_char.from_buffer(mapping)))


def _map_cpu_memfd(
    cpu_memfd: int | None,
    cpu_memfd_size: int,
    *,
    pin: bool,
) -> torch.Tensor | None:
    """Map the optional CPU tensor memfd into a 1-D `uint8` CPU tensor."""
    if cpu_memfd is None or cpu_memfd_size <= 0:
        if cpu_memfd is not None:
            close_fds_quietly([cpu_memfd])
        return None
    try:
        mapping = mmap.mmap(cpu_memfd, cpu_memfd_size)
    finally:
        close_fds_quietly([cpu_memfd])
    buf = (ctypes.c_ubyte * cpu_memfd_size).from_buffer(mapping)
    if pin:
        from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime

        runtime = get_device_runtime()
        addr = ctypes.addressof(buf)
        if runtime.register_host(addr, cpu_memfd_size):
            finalizer = weakref.finalize(buf, _unregister_cpu_memfd, runtime, mapping)
            finalizer.atexit = False  # type: ignore[misc]
        else:
            logger.warning(
                "Could not pin VRAM snapshot CPU memfd (%d bytes); "
                "using pageable host mapping",
                cpu_memfd_size,
            )
    return torch.frombuffer(buf, dtype=torch.uint8)


def _rebuild_buffers_from_slab(
    manifest: dict[str, Any],
    base_u8: torch.Tensor | None,
    cpu_base_u8: torch.Tensor | None,
    target_device: torch.device,
) -> list[torch.Tensor]:
    """Slice zero-copy byte buffers for every storage entry in `manifest`."""
    buffers: list[torch.Tensor] = []
    for entry in manifest["storages"]:
        nbytes = int(entry["nbytes"])
        dev = str(entry["device"])
        if nbytes == 0:
            buffers.append(
                torch.empty(
                    0,
                    dtype=torch.uint8,
                    device="cpu" if dev == "cpu" else target_device,
                )
            )
        elif dev == "cpu":
            assert cpu_base_u8 is not None
            off = int(entry["cpu_offset"])
            buffers.append(cpu_base_u8[off : off + nbytes])
        else:
            assert base_u8 is not None
            off = int(entry["slab_offset"])
            buffers.append(base_u8[off : off + nbytes])
    return buffers


def _requires_vram_eplb_cow(vllm_config: VllmConfig) -> bool:
    """Whether dynamic EPLB can mutate routed-expert weights in place on a VRAM slab.

    Static EPLB deployments (e.g. `step_interval >= 100_000` without elastic EP)
    never rebalance during serving; skipping CoW keeps routed experts zero-copy
    PROT_READ and avoids cloning ~28 GiB of HBM per warm restart.
    """
    if not _requires_eplb_cow(vllm_config):
        return False
    parallel_config = vllm_config.parallel_config
    step_interval = parallel_config.eplb_config.step_interval
    if (
        not parallel_config.enable_elastic_ep
        and step_interval >= _STATIC_EPLB_STEP_INTERVAL_THRESHOLD
    ):
        logger.info(
            "VRAM weight snapshot skipping EPLB CoW for static placement "
            "(step_interval=%d >= %d, enable_elastic_ep=False); routed experts "
            "stay zero-copy",
            step_interval,
            _STATIC_EPLB_STEP_INTERVAL_THRESHOLD,
        )
        return False
    return True


def _clone_readonly_non_param_buffers(
    manifest: dict[str, Any],
    buffers: list[torch.Tensor],
    tensors: dict[str, torch.Tensor],
) -> tuple[int, int]:
    """Clone GPU non-parameter buffers out of a `PROT_READ` VMM slab.

    Model `nn.Parameter` weights stay zero-copy `PROT_READ` on the VMM slab,
    while `register_buffer` tensors (e.g. EPLB routing tables / load counters,
    rotary caches, quantization scales) may be mutated in place during
    `profile_run()` or serving forward passes. Preserves intra-storage aliasing
    for buffer-only storages shared by multiple views.
    """
    views = manifest["tensors"]
    param_storages: set[int] = {
        int(view["storage"]) for view in views.values() if view["is_param"]
    }
    buffer_names_by_storage: dict[int, list[str]] = {}
    for name, view in views.items():
        if view["is_param"]:
            continue
        tensor = tensors[name]
        if tensor.device.type == "cpu":
            continue
        buffer_names_by_storage.setdefault(int(view["storage"]), []).append(name)

    cloned_count = 0
    cloned_bytes = 0
    for storage_idx, names in buffer_names_by_storage.items():
        if storage_idx not in param_storages and len(names) > 1:
            private_buf = buffers[storage_idx].clone()
            cloned_bytes += private_buf.nbytes
            for name in names:
                view = views[name]
                dtype = tensors[name].dtype
                offset = view["offset"]
                tensors[name] = torch.empty(
                    0, dtype=dtype, device=private_buf.device
                ).set_(
                    private_buf.untyped_storage(),
                    offset,
                    view["shape"],
                    view["stride"],
                )
                cloned_count += 1
        else:
            for name in names:
                cloned = tensors[name].clone()
                cloned_bytes += cloned.nbytes
                tensors[name] = cloned
                cloned_count += 1
    return cloned_count, cloned_bytes


def _build_model_from_vram_slab(
    vllm_config: VllmConfig,
    model_config: ModelConfig,
    prefix: str,
    manifest: dict[str, Any],
    slab: VramMappedSlab | None,
    base_u8: torch.Tensor | None,
    cpu_base_u8: torch.Tensor | None,
    loader: BaseModelLoader,
) -> nn.Module:
    """Build a model on `meta` and zero-copy bind tensors from `slab`."""
    device_index = torch.accelerator.current_device_index()
    target_device = torch.device(current_platform.device_type, device_index)
    buffers = _rebuild_buffers_from_slab(manifest, base_u8, cpu_base_u8, target_device)
    tensors = rebuild_tensors(manifest, buffers)

    if slab is not None and slab.read_only:
        buf_clone_start = time.perf_counter()
        n_bufs, n_buf_bytes = _clone_readonly_non_param_buffers(
            manifest, buffers, tensors
        )
        if n_bufs:
            logger.info(
                "VRAM weight snapshot cloned %d non-param buffers (%.2f MiB) "
                "into private writable HBM in %.1f ms",
                n_bufs,
                n_buf_bytes / (1 << 20),
                (time.perf_counter() - buf_clone_start) * 1000.0,
            )

    needs_cow = _requires_vram_eplb_cow(vllm_config)
    shared_ranges = [slab.byte_range] if (needs_cow and slab is not None) else []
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
        manifest,
        aliases=manifest.get("aliases", {}),
        attrs=manifest.get("attrs", {}),
        load_config=loader.load_config,
        before_process_weights=_pre_process_cow if needs_cow else None,
    )
    if scales := manifest.get("scales"):
        restore_scales(model, scales)
    if needs_cow:
        n_tensors, n_bytes = _cow_clone_eplb_expert_weights(model, shared_ranges)
        cow_stats[0] += n_tensors
        cow_stats[1] += n_bytes
        _verify_no_shared_expert_weights(model, shared_ranges)
        if cow_stats[0]:
            logger.info(
                "VRAM weight snapshot EPLB CoW cloned %d routed-expert tensors "
                "(%s GiB) into private writable HBM in %.1f ms; static weights "
                "stay zero-copy PROT_READ",
                cow_stats[0],
                format_gib(cow_stats[1]),
                (time.perf_counter() - cow_start) * 1000.0,
            )
    # Pin slab & backing byte tensors onto the model so VramMappedSlab.__del__
    # cannot unmap the CUDA VMM VA range while any parameter/buffer is alive.
    model._vram_weight_snapshot_refs = (slab, base_u8, cpu_base_u8)  # type: ignore[assignment]
    torch.accelerator.synchronize(device_index)
    bind_model_loader(model, loader)
    return model


def _reclaim_source_vram(device_index: int) -> None:
    torch.accelerator.synchronize(device_index)
    gc.collect()
    torch.accelerator.empty_cache()
    release_mem_allocator_cached_memory(rotate_active=True)


def _stream_storages_into_vram_slab(
    client: VramHolderClient,
    session_id: str,
    aligned_total_bytes: int,
    chunk_sizes: Sequence[int],
    plan: PackedStoragePlan,
    source_storages: list[torch.UntypedStorage | None],
    device_index: int,
    *,
    read_only: bool,
    driver: VmmDriver | None = None,
) -> tuple[VramMappedSlab, torch.Tensor]:
    """Stream GPU storages into incremental VMM chunks with bounded peak VRAM.

    Each source storage is copied into the mapped contiguous VA prefix and
    dropped immediately; whenever freed bytes reach one chunk size (or before
    allocating the next chunk), PyTorch and CuMemAllocator segments are
    reclaimed back to the CUDA driver so peak overhead stays ~1 chunk (~256 MiB)
    rather than 2x total weights.
    """
    slab = VramMappedSlab(
        aligned_total_bytes, device_index, driver=driver, read_only=False
    )
    try:
        base_u8 = slab.as_uint8_tensor()
        mapped_up_to = 0
        next_chunk = 0
        freed_since_reclaim = 0
        reclaim_threshold = min(
            chunk_sizes[0] if chunk_sizes else MAX_CHUNK_BYTES, 64 << 20
        )

        def _alloc_chunk_with_reclaim(chunk_idx: int) -> tuple[int, int]:
            nonlocal freed_since_reclaim
            try:
                return client.alloc_chunk(session_id, chunk_idx)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                _reclaim_source_vram(device_index)
                freed_since_reclaim = 0
                try:
                    return client.alloc_chunk(session_id, chunk_idx)
                except RuntimeError:
                    rem_count = sum(1 for x in source_storages if x is not None)
                    rem_bytes = sum(
                        x.nbytes() for x in source_storages if x is not None
                    )
                    free_b = total_b = alloc_b = resv_b = -1
                    with contextlib.suppress(Exception):
                        free_b, total_b = torch.accelerator.get_memory_info(
                            device_index
                        )
                        alloc_b = torch.accelerator.memory_allocated(device_index)
                        resv_b = torch.accelerator.memory_reserved(device_index)
                    logger.error(
                        "VRAM VMM alloc_chunk(%d/%d) OOM on dev=%d: "
                        "mapped=%s/%s GiB, remaining_src=%d (%s GiB), "
                        "cuda_free=%s/%s GiB, torch_alloc=%s GiB, torch_resv=%s GiB",
                        chunk_idx,
                        len(chunk_sizes),
                        device_index,
                        format_gib(mapped_up_to),
                        format_gib(aligned_total_bytes),
                        rem_count,
                        format_gib(rem_bytes),
                        format_gib(free_b) if free_b >= 0 else "?",
                        format_gib(total_b) if total_b >= 0 else "?",
                        format_gib(alloc_b) if alloc_b >= 0 else "?",
                        format_gib(resv_b) if resv_b >= 0 else "?",
                    )
                    raise

        for idx in plan.gpu_order:
            src = source_storages[idx]
            assert src is not None
            dst_off = plan.gpu_offsets[idx]
            nbytes = src.nbytes()
            dst_end = dst_off + nbytes
            while mapped_up_to < dst_end:
                if freed_since_reclaim >= reclaim_threshold:
                    _reclaim_source_vram(device_index)
                    freed_since_reclaim = 0
                fd, csize = _alloc_chunk_with_reclaim(next_chunk)
                slab.map_writable_chunk(mapped_up_to, csize, fd)
                mapped_up_to += csize
                next_chunk += 1

            src_bytes = storage_bytes(src)
            base_u8[dst_off:dst_end].copy_(src_bytes)
            del src_bytes
            source_storages[idx] = None
            del src
            freed_since_reclaim += nbytes

        while next_chunk < len(chunk_sizes):
            if freed_since_reclaim > 0:
                _reclaim_source_vram(device_index)
                freed_since_reclaim = 0
            fd, csize = _alloc_chunk_with_reclaim(next_chunk)
            slab.map_writable_chunk(mapped_up_to, csize, fd)
            mapped_up_to += csize
            next_chunk += 1

        _reclaim_source_vram(device_index)
        if read_only:
            slab.set_read_only()
        return slab, base_u8
    except BaseException:
        with contextlib.suppress(BaseException):
            slab.close()
        raise


def _detach_temporary_model_registries(
    model: nn.Module,
    vllm_config: VllmConfig,
    existing_sfc_keys: set[str],
    existing_rope_keys: set[Any],
) -> None:
    """Detach global hooks and registries referencing a temporary cold-loaded model.

    Callers MUST `del model` in their own frame immediately after calling this
    helper before invoking `_reclaim_source_vram(device_index)`, otherwise the
    caller's local reference keeps every parameter/buffer storage alive and
    prevents incremental VRAM reclamation during VMM streaming.
    """
    from vllm.compilation.wrapper import remove_bytecode_hooks
    from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT

    with contextlib.suppress(Exception):
        remove_bytecode_hooks(model)
    sfc = vllm_config.compilation_config.static_forward_context
    for key in list(sfc.keys()):
        if key not in existing_sfc_keys:
            sfc.pop(key, None)
    for key in list(_ROPE_DICT.keys()):
        if key not in existing_rope_keys:
            _ROPE_DICT.pop(key, None)
    # Break parameter/buffer references on the module tree proactively so even
    # if an external callback holds a sub-module briefly, raw GPU storages are
    # exclusively owned by `source_storages`.
    for module in model.modules():
        module._parameters.clear()
        module._buffers.clear()


def query_vram_snapshot_memory(vllm_config: VllmConfig) -> int:
    """Query persistent VRAM bytes currently held for this GPU by the holder.

    Called during `Worker.init_device()` before `MemorySnapshot` so
    `request_memory()` deducts externally held weights from the utilization
    budget instead of falsely failing with insufficient free VRAM on warm
    restarts.
    """
    socket_path = envs.VLLM_WEIGHT_SNAPSHOT_VRAM_SOCKET
    if not socket_path or not current_platform.is_cuda_alike():
        return 0
    gpu_uuid, device_index = _current_gpu_identity()
    try:
        with VramHolderClient(socket_path, timeout_s=_CONNECT_TIMEOUT_S) as client:
            resp = client.get_memory(gpu_uuid=gpu_uuid, device_index=device_index)
    except Exception as exc:
        if not envs.VLLM_WEIGHT_SNAPSHOT_VRAM_FALLBACK:
            raise RuntimeError(
                f"VRAM weight holder at {socket_path} is unavailable: {exc}"
            ) from exc
        logger.warning(
            "Cannot query VRAM weight holder at %s (%s); assuming 0 externally "
            "held weight bytes",
            socket_path,
            exc,
        )
        return 0

    gpu_key = str(resp.get("gpu_key") or gpu_uuid or f"dev:{device_index}")
    by_role = resp.get("by_role") or {}
    for role, nbytes in by_role.items():
        if int(nbytes) > 0:
            record_external_weight_charge(
                _charge_key(socket_path, gpu_key, str(role)), int(nbytes)
            )
    return int(resp.get("total_bytes", 0))


def _can_use_vram_pre_processed(model: nn.Module) -> str | None:
    """Return None if `model` supports `weights_already_processed`, else reason."""
    try:
        check_ipc_quant_support(model)
    except UnsupportedQuantForIPCError as exc:
        return str(exc)
    return None


def load_model_vram_snapshot(
    loader: BaseModelLoader,
    config: VllmConfig,
    model_config: ModelConfig,
    prefix: str,
    *,
    role: str,
) -> nn.Module | None:
    """Load or populate a single-copy CUDA VMM weight snapshot.

    Returns `None` only when the holder is unavailable and
    `VLLM_WEIGHT_SNAPSHOT_VRAM_FALLBACK=1` so the caller can fall back to
    `VLLM_WEIGHT_SNAPSHOT_DIR` or normal disk loading.
    """
    socket_path = envs.VLLM_WEIGHT_SNAPSHOT_VRAM_SOCKET
    assert socket_path is not None
    world = get_world_group()
    source = model_config.model_weights or model_config.model
    identity = snapshot_identity(
        config, model_config, source, role, prefix, get_tp_group().world_size
    )
    key = identity_key(identity)
    slab_norm_identity = orthogonal_env_normalized_identity(identity)
    norm_identity = slab_norm_identity if _vram_ignore_code_hash() else None
    read_only = envs.VLLM_WEIGHT_SNAPSHOT_VRAM_READONLY
    gpu_uuid, device_index = _current_gpu_identity()

    # Step 1: Probe holder BEFORE allocating any CUDA tensors on the worker.
    reachable = False
    hit = False
    hit_resp: dict[str, Any] | None = None
    hit_fds: list[int] = []
    miss_reason = "unreachable"
    try:
        with VramHolderClient(socket_path, timeout_s=_CONNECT_TIMEOUT_S) as client:
            resp, fds = client.get(
                gpu_uuid=gpu_uuid,
                device_index=device_index,
                role=role,
                cache_key=key,
                norm_identity=norm_identity,
            )
        reachable = True
        if resp.get("hit"):
            hit = True
            hit_resp = resp
            hit_fds = fds
        else:
            close_fds_quietly(fds)
            miss_reason = str(resp.get("reason", "miss"))
    except Exception as exc:
        close_fds_quietly(hit_fds)
        hit_fds = []
        miss_reason = str(exc)
        if world.rank == 0:
            logger.warning(
                "VRAM weight holder at %s unavailable for %s: %s",
                socket_path,
                role,
                exc,
            )

    all_hit = all_reduce_int(world.cpu_group, int(hit), ReduceOp.MIN) == 1
    if all_hit:
        assert hit_resp is not None
        exact_key_hit = hit_resp.get("cache_key") == key
        start = time.perf_counter()
        manifest = hit_resp["manifest"]
        chunk_sizes = [int(s) for s in hit_resp["chunk_sizes"]]
        has_cpu_memfd = bool(hit_resp.get("has_cpu_memfd", False))
        cpu_memfd_size = int(hit_resp.get("cpu_memfd_size", 0))
        cpu_fd: int | None = None
        if has_cpu_memfd:
            cpu_fd = hit_fds.pop()
        slab: VramMappedSlab | None = None
        base_u8: torch.Tensor | None = None
        rebuilt_model: nn.Module | None = None
        rebuild_err: Exception | None = None
        try:
            if chunk_sizes:
                slab = VramMappedSlab.from_fds(
                    hit_fds,
                    chunk_sizes,
                    device_index,
                    read_only=read_only,
                )
                hit_fds = []
                base_u8 = slab.as_uint8_tensor()
            else:
                close_fds_quietly(hit_fds)
                hit_fds = []
            any_pinned = any(
                s.get("device") == "cpu" and s.get("pinned")
                for s in manifest["storages"]
            )
            cpu_base_u8 = _map_cpu_memfd(cpu_fd, cpu_memfd_size, pin=any_pinned)
            cpu_fd = None
            rebuilt_model = _build_model_from_vram_slab(
                config,
                model_config,
                prefix,
                manifest,
                slab,
                base_u8,
                cpu_base_u8,
                loader,
            )
        except Exception as exc:
            close_fds_quietly(hit_fds)
            hit_fds = []
            if cpu_fd is not None:
                close_fds_quietly([cpu_fd])
                cpu_fd = None
            if slab is not None:
                with contextlib.suppress(BaseException):
                    slab.close()
                slab = None
            if exact_key_hit:
                raise
            rebuild_err = exc
        except BaseException:
            close_fds_quietly(hit_fds)
            if cpu_fd is not None:
                close_fds_quietly([cpu_fd])
            if slab is not None:
                with contextlib.suppress(BaseException):
                    slab.close()
            raise

        all_rebuilt = (
            True
            if exact_key_hit
            else all_reduce_int(
                world.cpu_group, int(rebuilt_model is not None), ReduceOp.MIN
            )
            == 1
        )
        if all_rebuilt and rebuilt_model is not None:
            logger.info(
                "VRAM weight snapshot %s HIT: mapped %.2f GiB (%d chunks, %s) "
                "zero-copy in %.3f s",
                role,
                int(hit_resp["aligned_total_bytes"]) / (1 << 30),
                len(chunk_sizes),
                "PROT_READ" if read_only else "PROT_READWRITE",
                time.perf_counter() - start,
            )
            return rebuilt_model

        if rebuilt_model is not None:
            del rebuilt_model
        if slab is not None:
            with contextlib.suppress(BaseException):
                slab.close()
            slab = None
        miss_reason = f"layout_changed_after_code_edit ({rebuild_err})"
        if world.rank == 0:
            logger.warning(
                "VRAM weight snapshot %s norm_identity hit could not rebuild "
                "current model layout (%s); evicting slab and cold-reloading",
                role,
                rebuild_err,
            )

    # Not every rank hit: close any FDs received by hitting ranks immediately.
    close_fds_quietly(hit_fds)
    hit_fds = []

    all_reachable = all_reduce_int(world.cpu_group, int(reachable), ReduceOp.MIN) == 1
    if not all_reachable:
        if not envs.VLLM_WEIGHT_SNAPSHOT_VRAM_FALLBACK:
            raise RuntimeError(
                f"VRAM weight holder at {socket_path} unavailable on one or "
                f"more ranks ({miss_reason})"
            )
        return None

    if world.rank == 0:
        logger.info(
            "VRAM weight snapshot %s MISS (%s); evicting stale slab and loading "
            "from checkpoint",
            role,
            miss_reason,
        )

    # Step 2: Single-copy guarantee — evict any stale slab for `(gpu, role)`
    # BEFORE `loader.initialize()` allocates GPU weight tensors.
    try:
        with VramHolderClient(socket_path, timeout_s=_CONNECT_TIMEOUT_S) as client:
            ev = client.evict(gpu_uuid=gpu_uuid, device_index=device_index, role=role)
        evicted_bytes = int(ev.get("evicted_bytes", 0))
        if evicted_bytes > 0:
            gpu_key = str(ev.get("gpu_key") or gpu_uuid or f"dev:{device_index}")
            record_external_weight_eviction(
                _charge_key(socket_path, gpu_key, role), evicted_bytes
            )
            logger.info(
                "VRAM weight snapshot %s evicted stale %.2f GiB before cold load",
                role,
                evicted_bytes / (1 << 30),
            )
    except Exception as exc:
        logger.warning(
            "Failed to pre-evict stale VRAM slab for %s (%s); continuing",
            role,
            exc,
        )

    # Step 3: Cold load through the configured loader, recording pre-load
    # registry keys so dropping the temporary model never disturbs earlier roles.
    from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT

    existing_sfc_keys = set(config.compilation_config.static_forward_context.keys())
    existing_rope_keys = set(_ROPE_DICT.keys())

    model = loader.initialize(config, model_config, prefix)
    model = loader.load_into(model, config, model_config)
    torch.accelerator.synchronize(device_index)

    unsupported_reason = _can_use_vram_pre_processed(model)
    all_supported = (
        all_reduce_int(world.cpu_group, int(unsupported_reason is None), ReduceOp.MIN)
        == 1
    )
    if not all_supported:
        if world.rank == 0:
            logger.warning(
                "VRAM weight snapshot %s skipped: %s (returning loaded model as-is)",
                role,
                unsupported_reason
                or "another rank does not support pre-processed restore",
            )
        return model

    # Step 4: Collect post-processed storages, drop temporary model wrappers so
    # each storage has refcount=1, stream chunk-by-chunk into VMM, and commit.
    pop_start = time.perf_counter()
    tensors, kinds, aliases = collect_tensors(model)
    manifest, raw_storages = build_manifest(tensors, kinds)
    attrs = export_model_attrs(model)
    scales = _collect_scales(model)
    del tensors, kinds

    storage_specs = [
        (idx, s.device.type, s.nbytes(), s.data_ptr())
        for idx, s in enumerate(raw_storages)
    ]
    plan = plan_storage_layout(storage_specs)
    source_storages: list[torch.UntypedStorage | None] = list(raw_storages)
    del raw_storages

    for idx, entry in enumerate(manifest["storages"]):
        if idx in plan.gpu_offsets:
            entry["slab_offset"] = plan.gpu_offsets[idx]
        elif idx in plan.cpu_offsets:
            entry["cpu_offset"] = plan.cpu_offsets[idx]

    manifest_payload: dict[str, Any] = {
        "schema": VRAM_SNAPSHOT_SCHEMA,
        "role": role,
        "identity": identity,
        "storages": manifest["storages"],
        "tensors": manifest["tensors"],
        "aliases": aliases,
        "attrs": attrs,
        "scales": scales,
    }

    _detach_temporary_model_registries(
        model, config, existing_sfc_keys, existing_rope_keys
    )
    model_wref = weakref.ref(model)
    del model
    _reclaim_source_vram(device_index)
    if model_wref() is not None and world.rank == 0:
        logger.warning(
            "VRAM weight snapshot %s: temporary model still has external "
            "references after drop (cleared module _parameters/_buffers)",
            role,
        )

    slab = None
    base_u8 = None
    cpu_memfd: int | None = None
    local_cpu_memfd: int | None = None
    session_id: str | None = None
    populated_ok = False
    client = VramHolderClient(socket_path, timeout_s=_TRANSFER_TIMEOUT_S)
    try:
        client.connect()
        begin = client.begin_write(
            gpu_uuid=gpu_uuid,
            device_index=device_index,
            role=role,
            cache_key=key,
            norm_identity=slab_norm_identity,
            total_bytes=plan.total_gpu_bytes,
            chunk_bytes=_vram_chunk_bytes(),
        )
        session_id = str(begin["session_id"])
        aligned_total = int(begin["aligned_total_bytes"])
        chunk_sizes = [int(s) for s in begin["chunk_sizes"]]
        extra_evicted = int(begin.get("evicted_bytes", 0))
        if extra_evicted > 0:
            gpu_key = str(begin.get("gpu_key") or gpu_uuid or f"dev:{device_index}")
            record_external_weight_eviction(
                _charge_key(socket_path, gpu_key, role), extra_evicted
            )

        cpu_memfd = _pack_cpu_storages_to_memfd(plan, source_storages)
        if cpu_memfd is not None:
            local_cpu_memfd = dup_cloexec(cpu_memfd)

        if aligned_total > 0:
            slab, base_u8 = _stream_storages_into_vram_slab(
                client,
                session_id,
                aligned_total,
                chunk_sizes,
                plan,
                source_storages,
                device_index,
                read_only=read_only,
            )
        populated_ok = True
    except Exception as exc:
        logger.exception(
            "VRAM weight snapshot %s cold population failed: %s", role, exc
        )
        if slab is not None:
            with contextlib.suppress(BaseException):
                slab.close()
            slab = None
            base_u8 = None
        if local_cpu_memfd is not None:
            close_fds_quietly([local_cpu_memfd])
            local_cpu_memfd = None

    all_populated = (
        all_reduce_int(world.cpu_group, int(populated_ok), ReduceOp.MIN) == 1
    )
    try:
        if session_id is not None:
            if all_populated:
                client.commit_write(
                    session_id,
                    manifest_payload,
                    cpu_memfd=cpu_memfd,
                    cpu_memfd_size=plan.total_cpu_bytes,
                )
            else:
                with contextlib.suppress(Exception):
                    client.abort_write(session_id)
    finally:
        if cpu_memfd is not None:
            close_fds_quietly([cpu_memfd])
        client.close()

    if not populated_ok:
        raise RuntimeError(
            f"VRAM weight snapshot {role} failed during cold population; "
            "see worker logs for details"
        )

    any_pinned = any(
        s.get("device") == "cpu" and s.get("pinned")
        for s in manifest_payload["storages"]
    )
    cpu_base_u8 = _map_cpu_memfd(local_cpu_memfd, plan.total_cpu_bytes, pin=any_pinned)
    local_cpu_memfd = None
    rebuilt = _build_model_from_vram_slab(
        config,
        model_config,
        prefix,
        manifest_payload,
        slab,
        base_u8,
        cpu_base_u8,
        loader,
    )
    logger.info(
        "VRAM weight snapshot %s %s: %.2f GiB (%d chunks, %s) in %.3f s",
        role,
        "POPULATED & COMMITTED" if all_populated else "LOCAL-ONLY (peer failed)",
        (slab.aligned_total_bytes if slab is not None else 0) / (1 << 30),
        len(slab._chunks) if slab is not None else 0,
        "PROT_READ" if read_only else "PROT_READWRITE",
        time.perf_counter() - pop_start,
    )
    return rebuilt
