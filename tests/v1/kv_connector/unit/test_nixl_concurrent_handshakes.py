# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for concurrent O(1) NIXL multi-peer handshakes & thread-safety."""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import msgspec
import numpy as np
import pytest
import torch
import zmq

from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    NixlAgentMetadata,
    NixlHandshakePayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)
from vllm.v1.kv_cache_interface import AttentionSpec

pytestmark = pytest.mark.cpu_test


class _ConcurrencyTrackingNixlWrapper:
    def __init__(self, native_delay_s: float = 0.03) -> None:
        self.native_delay_s = native_delay_s
        self._lock = threading.Lock()
        self.active_native = 0
        self.max_concurrent_native = 0
        self.init_agent_dlist_calls = 0
        self.remote_dlist_calls = 0
        self.added_agents: list[bytes] = []

    def _enter_native(self) -> None:
        with self._lock:
            self.active_native += 1
            self.max_concurrent_native = max(
                self.max_concurrent_native, self.active_native
            )

    def _exit_native(self) -> None:
        with self._lock:
            self.active_native -= 1

    def add_remote_agent(self, agent_metadata: bytes) -> str:
        self._enter_native()
        try:
            if self.native_delay_s > 0:
                time.sleep(self.native_delay_s)
            with self._lock:
                self.added_agents.append(agent_metadata)
                return f"agent_{agent_metadata.decode()}"
        finally:
            self._exit_native()

    def prep_xfer_dlist(
        self, agent_name: str, descs: np.ndarray, mem_type: str | None = None
    ) -> int:
        self._enter_native()
        try:
            if self.native_delay_s > 0:
                time.sleep(self.native_delay_s)
            with self._lock:
                if agent_name == "NIXL_INIT_AGENT":
                    self.init_agent_dlist_calls += 1
                    return 1000 + self.init_agent_dlist_calls
                self.remote_dlist_calls += 1
                return 2000 + self.remote_dlist_calls
        finally:
            self._exit_native()

    def release_dlist_handle(self, handle: int) -> None:
        pass

    def remove_remote_agent(self, agent_name: str) -> None:
        pass


def _make_test_worker(
    *,
    max_workers: int = 8,
    thread_safe_nixl_agent: bool = True,
    native_delay_s: float = 0.03,
) -> tuple[NixlBaseConnectorWorker, _ConcurrencyTrackingNixlWrapper, dict]:
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.float16,
    )
    block_len = 2 * 16 * 2 * 8 * 2  # 2 * block_size * heads * head_size * fp16 = 1024
    num_blocks = 32
    meta_block = torch.empty((1, 2, 16, 16), dtype=torch.int8, device="meta")
    views = {"kv": meta_block}
    serialized_views = {"kv": (0, tuple(meta_block.shape), tuple(meta_block.stride()))}

    worker = object.__new__(NixlBaseConnectorWorker)
    wrapper = _ConcurrencyTrackingNixlWrapper(native_delay_s=native_delay_s)
    worker.nixl_wrapper = wrapper
    worker._thread_safe_nixl_agent = thread_safe_nixl_agent
    worker._state_lock = threading.RLock()
    worker._handshake_lock = threading.RLock()
    worker._nixl_agent_lock = threading.RLock()
    worker._handshake_initiation_executor = ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="test-nixl-handshake",
    )
    worker._handshake_futures = {}
    worker._remote_agents = defaultdict(dict)
    worker._engine_clock_offset = {}
    worker._engine_last_active = {}
    worker._engine_ttl = 3600.0
    worker._engine_by_address = {}
    worker._ready_requests = queue.Queue()
    worker._failed_recv_reqs = queue.Queue()
    worker._recving_metadata = {}
    worker._recving_transfers = defaultdict(list)
    worker._failed_remote_engines = set()
    worker._disconnected_remote_engines = set()
    worker._invalid_remote_engines = set()
    worker.xfer_stats = NixlKVConnectorStats()

    worker.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        uses_dsv41_encoder_only_handoff=False,
        uses_dsv41_exact_yoco_handoff=False,
    )
    worker.kv_cache_config = SimpleNamespace(
        transfer_group_index_by_layer={"layers.0.attn": 0},
    )
    worker.engine_id = "decode_engine"
    worker.tp_rank = 0
    worker.world_size = 1
    worker.transfer_tp_rank = 0
    worker.transfer_tp_size = 1
    worker.pcp_size = 1
    worker.dcp_size = 1
    worker.dcp_rank = 0
    worker.pp_size = 1
    worker.device_id = 0
    worker.use_host_buffer = True  # skips CUDA set_device on CPU test host
    worker.host_buffer_kv_cache_layout = "LBNHC"
    worker.kv_cache_layout = "LBNHC"
    worker.backend_name = "FLASH_ATTN"
    worker.nixl_memory_type = "VRAM"
    worker.compat_hash = "compat_hash_v1"
    worker.enforce_compat_hash = True
    worker.use_mla = False
    worker._is_csa_linear = False
    worker._has_mamba = False
    worker._is_hma_required = False
    worker._has_packed_cache = False
    worker._supports_pp_hma = False
    worker._mixed_mem_types = False
    worker._skip_dram_xfer = False
    worker._decoupled_ssm_num_blocks = None
    worker._dcp_replicated_groups = set()
    worker._physical_blocks_per_logical_kv_block = 1
    worker._physical_blocks_per_group = [1]
    worker._group_spec_types = (AttentionSpec,)
    worker.block_size = 16
    worker.num_blocks = num_blocks
    worker._layer_specs = {"layers.0.attn": spec}
    worker._set_region_layers([["layers.0.attn"]])
    worker._layer_views = {"layers.0.attn": (views, True)}
    worker.block_len_per_layer = [block_len]
    worker.block_stride_per_layer = [block_len]
    worker.region_num_blocks = [num_blocks]
    worker.region_mem_types = ["VRAM"]
    worker.kv_caches_base_addr = defaultdict(dict)
    worker.kv_caches_base_addr["decode_engine"][0] = [0x1000_0000]
    worker.dst_num_blocks = {}
    worker._remote_stages = {}
    worker._remote_physical_blocks_per_group = {}
    worker._remote_block_splits = {}
    worker._local_desc_lists = {}
    worker._push_senders = defaultdict(dict)
    worker.source_ranks = {}
    worker.remote_group_ids = {}

    class _DummyAttnBackend:
        @staticmethod
        def get_name() -> str:
            return "FLASH_ATTN"

    worker.transfer_topo = TransferTopology(
        tp_rank=0,
        tp_size=1,
        block_size=16,
        engine_id="decode_engine",
        is_mla=False,
        total_num_kv_heads=2,
        attn_backends=[_DummyAttnBackend()],
        dcp_size=1,
        tensor_shape=(2, num_blocks, 16, 2, 8),
        is_mamba=False,
    )

    peer_template = {
        "block_len": block_len,
        "num_blocks": num_blocks,
        "serialized_views": serialized_views,
    }
    return worker, wrapper, peer_template


def _start_mock_peer_server(
    ctx: zmq.Context,
    engine_id: str,
    template: dict,
    *,
    delay_s: float,
    clock_delta_s: float,
    stop_event: threading.Event,
) -> tuple[int, threading.Thread]:
    sock = ctx.socket(zmq.REP)
    port = sock.bind_to_random_port("tcp://127.0.0.1")
    agent_meta = NixlAgentMetadata(
        engine_id=engine_id,
        agent_metadata=engine_id.encode(),
        kv_caches_base_addr=[0x2000_0000 + port * 0x1000],
        device_id=0,
        num_blocks=template["num_blocks"],
        block_lens=[template["block_len"]],
        attn_backend_name="FLASH_ATTN",
        kv_cache_layout="LBNHC",
        block_size=16,
        region_members=[["layers.0.attn"]],
        block_strides=[template["block_len"]],
        region_num_blocks=[template["num_blocks"]],
        region_group_ids=[0],
        region_mem_types=["VRAM"],
        layer_group_ids={"layers.0.attn": 0},
        layer_meta_tensors={"layers.0.attn": template["serialized_views"]},
        physical_blocks_per_group=[1],
    )
    payload_bytes = msgspec.msgpack.encode(
        NixlHandshakePayload(
            compatibility_hash="compat_hash_v1",
            agent_metadata_bytes=msgspec.msgpack.encode(agent_meta),
        )
    )

    def _serve() -> None:
        try:
            sock.setsockopt(zmq.RCVTIMEO, 100)
            while not stop_event.is_set():
                try:
                    raw = sock.recv()
                except zmq.Again:
                    continue
                cmd, pp_rank, tp_rank = msgspec.msgpack.decode(raw)
                assert cmd == GET_META_MSG
                assert (pp_rank, tp_rank) == (0, 0)
                time.sleep(delay_s)
                remote_clock = msgspec.msgpack.encode(
                    time.perf_counter() + clock_delta_s
                )
                sock.send_multipart([payload_bytes, remote_clock])
        finally:
            sock.close(linger=0)

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    return port, thread


@pytest.mark.parametrize("thread_safe_agent", [True, False])
def test_concurrent_peer_handshakes_run_in_parallel_o1_wall_clock(thread_safe_agent):
    num_peers = 6
    peer_delay_s = 0.22
    worker, wrapper, template = _make_test_worker(
        max_workers=8,
        thread_safe_nixl_agent=thread_safe_agent,
        native_delay_s=0.03,
    )
    ctx = zmq.Context()
    stop_event = threading.Event()
    servers: list[tuple[str, int, float, threading.Thread]] = []
    try:
        for i in range(num_peers):
            eid = f"prefill_dp{i}"
            delta = float(i * 10)
            port, th = _start_mock_peer_server(
                ctx,
                eid,
                template,
                delay_s=peer_delay_s,
                clock_delta_s=delta,
                stop_event=stop_event,
            )
            servers.append((eid, port, delta, th))

        t0 = time.perf_counter()
        futures = []
        for eid, port, _, _ in servers:
            fut = worker._ensure_handshake(eid, "127.0.0.1", port, tp_size=1)
            assert fut is not None
            futures.append((eid, fut))

        for _, fut in futures:
            fut.result(timeout=5.0)
        elapsed = time.perf_counter() - t0

        # Serial execution of 6 peers x (0.22s ZMQ + 0.06s native) would take >= 1.5s.
        # Concurrent execution finishes well under 1.0s!
        serial_floor = num_peers * peer_delay_s
        assert elapsed < serial_floor * 0.75, (
            f"Expected O(1) parallel handshake (< {serial_floor * 0.75:.2f}s), "
            f"took {elapsed:.2f}s"
        )

        # Wait briefly for done_callbacks to populate _remote_agents & clock offsets.
        deadline = time.perf_counter() + 1.0
        while len(worker._remote_agents) < num_peers and time.perf_counter() < deadline:
            time.sleep(0.005)

        assert len(worker._remote_agents) == num_peers
        # Local NIXL_INIT_AGENT descriptor list must be created ONCE and shared!
        assert wrapper.init_agent_dlist_calls == 1
        assert wrapper.remote_dlist_calls == num_peers

        if thread_safe_agent:
            assert wrapper.max_concurrent_native >= 2
        else:
            assert wrapper.max_concurrent_native == 1

        for eid, _, expected_delta, _ in servers:
            assert worker._remote_agents[eid][(0, 0)] == f"agent_{eid}"
            assert abs(worker._engine_clock_offset[eid] - expected_delta) < 0.3
            assert eid in worker._remote_stages
            assert worker.source_ranks[eid] == [(0,)]
    finally:
        stop_event.set()
        for _, _, _, th in servers:
            th.join(timeout=2.0)
        worker._handshake_initiation_executor.shutdown(wait=True)
        ctx.destroy(linger=0)


def test_drain_pending_handshakes_waits_for_all_multi_worker_futures():
    worker, _, _ = _make_test_worker(max_workers=4)
    release = threading.Event()
    completed: list[str] = []

    def _slow_job(eid: str):
        release.wait(timeout=5.0)
        completed.append(eid)
        return {(0, 0): f"agent_{eid}"}, 0.0

    try:
        for i in range(3):
            eid = f"peer_{i}"
            fut = worker._handshake_initiation_executor.submit(_slow_job, eid)
            worker._handshake_futures[eid] = fut

            def _cb(f, key=eid):
                with worker._get_handshake_lock():
                    worker._handshake_futures.pop(key, None)

            fut.add_done_callback(_cb)

        # Release asynchronously after 80ms; _drain_pending_handshakes must wait
        # for ALL 3 multi-worker futures even though 1 worker slot is idle!
        def _delayed_release():
            time.sleep(0.08)
            release.set()

        threading.Thread(target=_delayed_release, daemon=True).start()
        worker._drain_pending_handshakes()
        assert sorted(completed) == ["peer_0", "peer_1", "peer_2"]
        assert worker._handshake_futures == {}
    finally:
        release.set()
        worker._handshake_initiation_executor.shutdown(wait=True)
