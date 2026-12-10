# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMA copy backend for GPU<->CPU block transfers."""

from __future__ import annotations

import queue
import threading

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)

logger = init_logger(__name__)


class DmaCopyBackend:
    """cuMemcpyBatchAsync / hipMemcpyBatchAsync backend with split H2D/D2H threads.

    Dedicated load (H2D) and store (D2H) worker threads submit independently to
    ``load_stream`` and ``store_stream`` so large D2H descriptor builds and
    chunked batch-memcpy calls never delay queued H2D load submissions.

    Thread-safety / non-overlap invariant:
    - ``SimpleCPUOffloadScheduler`` pins every in-flight GPU and CPU block via
      ``BlockPool.touch`` until the transfer's completion event is reported back
      to the scheduler. Concurrent loads and stores therefore always operate on
      disjoint physical GPU and CPU block IDs.
    - Each worker thread owns an exclusive queue, stream, and
      ``BatchMemcpyParams`` (including its own ``fail_idx`` buffer), and appends
      only to the caller-supplied direction-specific ``events_list``.
    - Both worker threads bind the CUDA/HIP device context on startup via
      ``current_platform.set_device(device)``.
    """

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._ssm_store_params: BatchMemcpyParams | None = None
        self._ssm_load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._load_queue: queue.SimpleQueue | None = None
        self._store_queue: queue.SimpleQueue | None = None
        self._load_thread: threading.Thread | None = None
        self._store_thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self._shutdown: bool = False

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
        *,
        ssm_gpu_caches: dict[str, torch.Tensor] | None = None,
        ssm_cpu_caches: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self._load_stream = load_stream
        self._store_stream = store_stream

        # Stores read the live KV cache -> STREAM (paired with the compute-done
        # wait in wait_for_save); loads read stable pinned host memory -> ANY.
        self._store_params = build_params(
            gpu_caches,
            cpu_caches,
            store_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )
        self._load_params = build_params(
            cpu_caches,
            gpu_caches,
            load_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
        )
        if ssm_gpu_caches and ssm_cpu_caches:
            self._ssm_store_params = build_params(
                ssm_gpu_caches,
                ssm_cpu_caches,
                store_stream,
                src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            )
            self._ssm_load_params = build_params(
                ssm_cpu_caches,
                ssm_gpu_caches,
                load_stream,
                src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
            )

        self._load_queue = queue.SimpleQueue()
        self._store_queue = queue.SimpleQueue()
        self._load_thread = threading.Thread(
            target=self._copy_loop,
            args=(self._load_queue, device, load_stream),
            name="kv-offload-load",
            daemon=True,
        )
        self._store_thread = threading.Thread(
            target=self._copy_loop,
            args=(self._store_queue, device, store_stream),
            name="kv-offload-store",
            daemon=True,
        )
        self._load_thread.start()
        self._store_thread.start()

    def check_error(self) -> None:
        """Re-raise the first exception encountered by either copy worker thread."""
        err = self._error
        if err is not None:
            raise err

    def _record_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc
        logger.exception("DmaCopyBackend copy thread failed")

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]],
        wait_event: torch.Event | None = None,
        *,
        ssm_src_blocks: list[int] | None = None,
        ssm_dst_blocks: list[int] | None = None,
    ) -> None:
        self.check_error()
        if self._shutdown:
            raise RuntimeError("DmaCopyBackend has been shut down")
        if is_store:
            q = self._store_queue
            params = self._store_params
            ssm_params = self._ssm_store_params
        else:
            q = self._load_queue
            params = self._load_params
            ssm_params = self._ssm_load_params
        assert params is not None and q is not None
        if ssm_src_blocks:
            assert ssm_params is not None and ssm_dst_blocks is not None
        q.put(
            (
                src_blocks,
                dst_blocks,
                params,
                ssm_src_blocks or [],
                ssm_dst_blocks or [],
                ssm_params,
                event_idx,
                events_list,
                wait_event,
            )
        )

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        for q in (self._load_queue, self._store_queue):
            if q is not None:
                q.put(None)
        for thread in (self._load_thread, self._store_thread):
            if thread is not None:
                thread.join(timeout=5.0)

    def _copy_loop(
        self,
        q: queue.SimpleQueue,
        device: torch.device,
        stream: torch.cuda.Stream,
    ) -> None:
        try:
            current_platform.set_device(device)
            while True:
                item = q.get()
                if item is None:
                    return
                (
                    src_blocks,
                    dst_blocks,
                    params,
                    ssm_src_blocks,
                    ssm_dst_blocks,
                    ssm_params,
                    event_idx,
                    events_list,
                    wait_event,
                ) = item
                if wait_event is not None:
                    stream.wait_event(wait_event)
                if src_blocks:
                    copy_blocks(src_blocks, dst_blocks, params)
                if ssm_src_blocks:
                    assert ssm_params is not None
                    copy_blocks(ssm_src_blocks, ssm_dst_blocks, ssm_params)
                event = torch.Event()
                event.record(stream)
                events_list.append((event_idx, event))
        except BaseException as exc:
            self._record_error(exc)
