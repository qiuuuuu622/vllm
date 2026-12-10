# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-TOCTOU DP master port handshake tests (#390)."""

from __future__ import annotations

import multiprocessing as mp
import socket
import threading
import traceback
from multiprocessing.queues import Queue
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch
import zmq
from torch.distributed import TCPStore

from vllm.config.parallel import ParallelConfig
from vllm.config.utils import hash_config
from vllm.distributed.utils import create_tcp_store, get_cached_tcp_store_client
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.utils import (
    CoreEngine,
    CoreEngineLaunch,
    CoreEngineState,
    EngineHandshakeMetadata,
    EngineZmqAddresses,
    launch_core_engines,
    wait_for_engine_startup,
)

RESULT_TIMEOUT_S = 240


def _bind_squatter(host: str = "127.0.0.1") -> tuple[socket.socket, int]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind((host, 0))
    s.listen(1)
    return s, s.getsockname()[1]


def test_wait_for_engine_startup_broadcasts_rank0_coord_store_when_rank1_joins_first():
    """When the frontend did not pre-create a coord store, rank 1's INIT is
    deferred until rank 0's HELLO arrives with its kernel-bound TCPStore port,
    which is then broadcast to all ranks with zero TOCTOU."""
    frontend_pc = ParallelConfig(data_parallel_size=2, data_parallel_size_local=2)
    frontend_pc.data_parallel_master_ip = "127.0.0.1"
    frontend_pc._coord_store_port = 0

    rank0_pc = ParallelConfig(
        data_parallel_size=2, data_parallel_size_local=2, data_parallel_rank=0
    )
    rank0_pc.data_parallel_master_ip = "127.0.0.1"
    rank0_pc._coord_store_port = 0

    rank1_pc = ParallelConfig(
        data_parallel_size=2, data_parallel_size_local=2, data_parallel_rank=1
    )
    rank1_pc.data_parallel_master_ip = "127.0.0.1"
    rank1_pc._coord_store_port = 0

    rank0_store = EngineCoreProc._maybe_create_rank0_coord_store(rank0_pc)
    assert isinstance(rank0_store, TCPStore)
    rank0_port = int(rank0_store.port)
    assert rank0_port > 0
    assert EngineCoreProc._maybe_create_rank0_coord_store(rank1_pc) is None

    core_engines = [CoreEngine(index=0, local=True), CoreEngine(index=1, local=True)]
    launch = CoreEngineLaunch(
        engine_manager=None,
        coordinator=None,
        addresses=EngineZmqAddresses(inputs=[], outputs=[]),
        tensor_queue=None,
    )

    ctx = zmq.Context()
    endpoint = "inproc://zero-toctou-rank0-broadcast"
    router = ctx.socket(zmq.ROUTER)
    router.bind(endpoint)

    rank1_hello_sent = threading.Event()
    errors: list[BaseException] = []

    def _run_rank1() -> None:
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, core_engines[1].identity)
        sock.connect(endpoint)
        try:
            sock.send(
                msgspec.msgpack.encode(
                    {"status": "HELLO", "local": True, "headless": False}
                )
            )
            rank1_hello_sent.set()
            assert sock.poll(timeout=5000), "rank 1 timed out waiting for INIT"
            init_msg = msgspec.msgpack.decode(sock.recv(), type=EngineHandshakeMetadata)
            for k, v in init_msg.parallel_config.items():
                setattr(rank1_pc, k, v)
            sock.send(
                msgspec.msgpack.encode(
                    {
                        "status": "READY",
                        "local": True,
                        "headless": False,
                        "parallel_config_hash": "same-hash",
                    }
                )
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            sock.close(linger=0)

    def _run_rank0() -> None:
        assert rank1_hello_sent.wait(timeout=5.0)
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, core_engines[0].identity)
        sock.connect(endpoint)
        try:
            EngineCoreProc.startup_handshake(
                sock,
                local_client=True,
                headless=False,
                parallel_config=rank0_pc,
                coord_store_port=rank0_port,
            )
            sock.send(
                msgspec.msgpack.encode(
                    {
                        "status": "READY",
                        "local": True,
                        "headless": False,
                        "parallel_config_hash": "same-hash",
                    }
                )
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            sock.close(linger=0)

    t1 = threading.Thread(target=_run_rank1, daemon=True)
    t0 = threading.Thread(target=_run_rank0, daemon=True)
    t1.start()
    t0.start()
    try:
        wait_for_engine_startup(
            router,
            core_engines,
            frontend_pc,
            coordinated_dp=True,
            cache_config=None,  # type: ignore[arg-type]
            launch=launch,
        )
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
    finally:
        router.close(linger=0)
        ctx.term()

    assert not errors, f"Worker handshake threads failed: {errors}"
    assert all(e.state == CoreEngineState.READY for e in core_engines)
    assert frontend_pc._coord_store_port == rank0_port
    assert rank0_pc._coord_store_port == rank0_port
    assert rank1_pc._coord_store_port == rank0_port

    # Confirm rank 1 can immediately reach rank 0's live coordination TCPStore.
    client = TCPStore(
        "127.0.0.1", rank1_pc._coord_store_port, is_master=False, wait_for_workers=False
    )
    client.set("probe", "ok")
    assert client.get("probe") == b"ok"


@pytest.mark.parametrize("frontend_adopts_rank0", [True, False])
def test_perform_handshake_retains_or_drops_rank0_coord_store(
    frontend_adopts_rank0: bool,
) -> None:
    """EngineCoreProc keeps its rank-0 coord store alive iff the frontend adopts
    it; if the frontend supplies its own store, rank 0 drops the unused one."""
    pc = ParallelConfig(
        data_parallel_size=2, data_parallel_size_local=2, data_parallel_rank=0
    )
    pc.data_parallel_master_ip = "127.0.0.1"
    pc._coord_store_port = 0
    vllm_config = SimpleNamespace(parallel_config=pc)

    proc = object.__new__(EngineCoreProc)
    proc._coord_store = None

    ctx = zmq.Context()
    endpoint = f"inproc://perform-handshake-retain-{frontend_adopts_rank0}"
    router = ctx.socket(zmq.ROUTER)
    router.bind(endpoint)

    frontend_store = (
        None
        if frontend_adopts_rank0
        else create_tcp_store(
            "127.0.0.1", 0, is_master=True, world_size=-1, wait_for_workers=False
        )
    )
    observed_hello: dict[str, Any] = {}

    def _frontend_responder() -> None:
        ident, hello_bytes = router.recv_multipart()
        observed_hello.update(msgspec.msgpack.decode(hello_bytes))
        if frontend_adopts_rank0:
            advertised_port = observed_hello["coord_store_port"]
        else:
            assert frontend_store is not None
            advertised_port = frontend_store.port
        init_msg = EngineHandshakeMetadata(
            addresses=EngineZmqAddresses(inputs=[], outputs=[]),
            parallel_config={"_coord_store_port": advertised_port},
        )
        router.send_multipart((ident, msgspec.msgpack.encode(init_msg)))
        router.recv_multipart()  # READY

    server = threading.Thread(target=_frontend_responder, daemon=True)
    server.start()
    try:
        with proc._perform_handshake(
            ctx,
            endpoint,
            b"\x00\x00",
            local_client=True,
            headless=False,
            vllm_config=vllm_config,  # type: ignore[arg-type]
            parallel_config_to_update=pc,
        ):
            if frontend_adopts_rank0:
                assert proc._coord_store is not None
                assert pc._coord_store_port == observed_hello["coord_store_port"]
            else:
                assert proc._coord_store is None
                assert frontend_store is not None
                assert pc._coord_store_port == frontend_store.port
        server.join(timeout=5.0)
    finally:
        proc._coord_store = None
        router.close(linger=0)
        ctx.term()

    assert observed_hello.get("coord_store_port", 0) > 0


def test_launch_core_engines_holds_coord_store_when_local_engine_count_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dedicated rank-0 API server (local_engine_count == 0) must still host
    a live coordination TCPStore and attach it to DPCoordinator."""

    class _FakeCoordinator:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.proc = SimpleNamespace(pid=12345)
            self._coord_store: object | None = None

        def wait_for_startup(self) -> None:
            pass

        def get_engine_socket_addresses(self) -> tuple[str, str]:
            return ("inproc://coord-in", "inproc://coord-out")

        def get_stats_publish_address(self) -> str:
            return "inproc://stats"

    pc = ParallelConfig(
        data_parallel_size=2,
        data_parallel_size_local=0,
        data_parallel_rank=0,
        data_parallel_backend="mp",
    )
    pc.data_parallel_master_ip = "127.0.0.1"
    pc.data_parallel_rpc_port = 0
    pc._coord_store_port = 0

    vllm_config = SimpleNamespace(
        parallel_config=pc,
        model_config=SimpleNamespace(is_moe=True, multimodal_config=None),
        logging_config=None,
        cache_config=None,
        needs_dp_coordinator=True,
    )

    monkeypatch.setattr("vllm.v1.engine.utils.DPCoordinator", _FakeCoordinator)
    monkeypatch.setattr(
        "vllm.v1.engine.utils.wait_for_engine_startup", lambda *a, **kw: None
    )

    with launch_core_engines(
        vllm_config,  # type: ignore[arg-type]
        executor_class=object,  # type: ignore[arg-type]
        collect_stats=False,
        addresses=EngineZmqAddresses(inputs=[], outputs=[]),
    ) as engine_launch:
        assert engine_launch.engine_manager is None
        assert engine_launch.coordinator is not None
        assert pc._coord_store_port > 0
        assert engine_launch.coordinator._coord_store is not None
        client = TCPStore(
            "127.0.0.1", pc._coord_store_port, is_master=False, wait_for_workers=False
        )
        client.set("headless_probe", "ok")
        assert client.get("headless_probe") == b"ok"


def test_pick_stateless_dp_port_unique_keys_error_cleanup_and_hash() -> None:
    """Repeated calls / retries use distinct coordination keys, errors close the
    listening socket, and _stateless_dp_port_seq does not alter config hashes."""
    get_cached_tcp_store_client.cache_clear()
    coord_store = create_tcp_store(
        "127.0.0.1", 0, is_master=True, world_size=-1, wait_for_workers=False
    )

    pc0 = ParallelConfig(data_parallel_size=2, data_parallel_rank=0)
    pc0.data_parallel_master_ip = "127.0.0.1"
    pc0._coord_store_port = coord_store.port

    pc1 = ParallelConfig(data_parallel_size=2, data_parallel_rank=1)
    pc1.data_parallel_master_ip = "127.0.0.1"
    pc1._coord_store_port = coord_store.port

    h_before = hash_config(pc0)
    p0, s0 = pc0._pick_stateless_dp_port(seq=0, attempt=0)
    p0_retry, s0_retry = pc0._pick_stateless_dp_port(seq=0, attempt=1)
    p1_call, s1_call = pc0._pick_stateless_dp_port(seq=1, attempt=0)
    try:
        assert s0 is not None and s0_retry is not None and s1_call is not None
        assert len({p0, p0_retry, p1_call}) == 3
        assert pc1._pick_stateless_dp_port(seq=0, attempt=0) == (p0, None)
        assert pc1._pick_stateless_dp_port(seq=0, attempt=1) == (p0_retry, None)
        assert pc1._pick_stateless_dp_port(seq=1, attempt=0) == (p1_call, None)
    finally:
        for sock in (s0, s0_retry, s1_call):
            if sock is not None:
                sock.close()

    pc0._stateless_dp_port_seq = 7
    assert hash_config(pc0) == h_before

    # Verify IPv6 loopback binding when supported by the host kernel.
    probe_v6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    try:
        probe_v6.bind(("::1", 0))
        ipv6_ok = True
    except OSError:
        ipv6_ok = False
    finally:
        probe_v6.close()

    if ipv6_ok:
        pc_v6 = ParallelConfig(data_parallel_size=2, data_parallel_rank=0)
        pc_v6.data_parallel_master_ip = "::1"
        pc_v6._coord_store_port = coord_store.port
        v6_port, v6_sock = pc_v6._pick_stateless_dp_port(seq=2, attempt=0)
        try:
            assert v6_sock is not None
            assert v6_sock.family == socket.AF_INET6
            assert v6_port > 0
        finally:
            if v6_sock is not None:
                v6_sock.close()


def _join_stateless_dp_group(
    dp_rank: int, coord_store_port: int, squatted_port: int, result: Queue
) -> None:
    """Bring up one DP rank's stateless DP group and report its all-reduce."""
    try:
        pc = ParallelConfig(data_parallel_size=2, data_parallel_rank=dp_rank)
        pc.data_parallel_master_ip = "127.0.0.1"
        pc.data_parallel_master_port = squatted_port
        pc._data_parallel_master_port_list = [squatted_port]
        pc._coord_store_port = coord_store_port
        pg, _store = pc.stateless_init_dp_group(return_store=True)
        reduced = torch.tensor([dp_rank + 10])
        torch.distributed.all_reduce(reduced, group=pg)
        result.put((dp_rank, int(reduced.item()), None))
    except Exception:
        result.put((dp_rank, None, traceback.format_exc()))


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="gloo backend required"
)
def test_stateless_dp_group_survives_squatted_preallocated_port() -> None:
    """With coord_store_port active, stateless_init_dp_group binds port 0
    directly and succeeds even when the pre-allocated port is held by a squatter.

    Each DP rank runs in its own process, as in production. Thread-ranks would
    share the process-wide cached coord-store client, and rank 1 blocked in its
    get would hold that client against rank 0's set.
    """
    squatter, squatted_port = _bind_squatter("127.0.0.1")
    try:
        coord_store = create_tcp_store(
            "127.0.0.1", 0, is_master=True, world_size=-1, wait_for_workers=False
        )
        ctx = mp.get_context("spawn")
        result: Queue = ctx.Queue()
        procs = [
            ctx.Process(
                target=_join_stateless_dp_group,
                args=(dp_rank, coord_store.port, squatted_port, result),
            )
            for dp_rank in range(2)
        ]
        for proc in procs:
            proc.start()
        reports: list[tuple[int, int | None, str | None]] = []
        try:
            while len(reports) < len(procs):
                reports.append(result.get(timeout=RESULT_TIMEOUT_S))
                if reports[-1][2] is not None:
                    break  # the peer would wait on this rank; do not wait for it
        finally:
            for proc in procs:
                proc.join(timeout=30)
                if proc.is_alive():
                    proc.kill()
    finally:
        squatter.close()

    for dp_rank, _, error in reports:
        assert error is None, f"DP rank {dp_rank} failed:\n{error}"
    assert {dp_rank: reduced for dp_rank, reduced, _ in reports} == {0: 21, 1: 21}
    bound_port = int(coord_store.get("dp_master_port").decode())
    assert bound_port != squatted_port
