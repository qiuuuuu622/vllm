# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for overlapping EngineCore HELLO->INIT handshake with frontend init."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from types import SimpleNamespace

import msgspec
import pytest
import zmq

import vllm.v1.engine.utils as engine_utils
from vllm.config import CacheConfig, ParallelConfig
from vllm.v1.engine.utils import EngineHandshakeMetadata, EngineZmqAddresses

pytestmark = pytest.mark.cpu_test


class _FakeCoreEngineProcManager:
    instances: list[_FakeCoreEngineProcManager] = []
    timing: dict[str, float] = {}

    def __init__(self, **kwargs) -> None:
        self._stop_r, self._stop_w = os.pipe()
        self.shutdown_called = False
        type(self).instances.append(self)
        self._thread = threading.Thread(
            target=self._simulate_engine_core,
            args=(kwargs["handshake_address"], type(self).timing),
            daemon=True,
        )
        self._thread.start()

    def _simulate_engine_core(
        self, handshake_address: str, timing: dict[str, float]
    ) -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, (0).to_bytes(2, "little"))
        sock.connect(handshake_address)
        try:
            time.sleep(0.01)
            timing["hello_sent"] = time.perf_counter()
            sock.send(
                msgspec.msgpack.encode(
                    {"status": "HELLO", "local": True, "headless": False}
                )
            )
            if not sock.poll(timeout=3000):
                return
            init_bytes = sock.recv()
            init_meta = msgspec.msgpack.decode(init_bytes, type=EngineHandshakeMetadata)
            assert init_meta.addresses.inputs == ["ipc:///tmp/fake_in"]
            timing["init_received"] = time.perf_counter()

            time.sleep(0.15)
            sock.send(
                msgspec.msgpack.encode(
                    {"status": "READY", "local": True, "headless": False}
                )
            )
            timing["ready_sent"] = time.perf_counter()
        finally:
            sock.close(linger=0)
            ctx.destroy(linger=0)

    def sentinels(self) -> list[int]:
        return [self._stop_r]

    def finished_procs(self) -> dict[str, int]:
        return {}

    def shutdown(self) -> None:
        self.shutdown_called = True
        with contextlib.suppress(OSError):
            os.write(self._stop_w, b"x")


def test_background_handshake_unblocks_hello_init_during_frontend_setup(monkeypatch):
    _FakeCoreEngineProcManager.instances = []
    _FakeCoreEngineProcManager.timing = {}
    monkeypatch.setattr(
        engine_utils, "CoreEngineProcManager", _FakeCoreEngineProcManager
    )

    parallel_config = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=1,
        data_parallel_size_local=1,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=SimpleNamespace(multimodal_config=None, is_moe=False),
        cache_config=CacheConfig(),
        needs_dp_coordinator=False,
    )
    addresses = EngineZmqAddresses(
        inputs=["ipc:///tmp/fake_in"],
        outputs=["ipc:///tmp/fake_out"],
    )

    with engine_utils.launch_core_engines(
        vllm_config,  # type: ignore[arg-type]
        executor_class=object,  # type: ignore[arg-type]
        collect_stats=False,
        addresses=addresses,
        background_handshake=True,
    ):
        # Simulate slow tokenizer + chat template + API route construction (350ms).
        time.sleep(0.35)
        _FakeCoreEngineProcManager.timing["frontend_done"] = time.perf_counter()

    timing = _FakeCoreEngineProcManager.timing
    assert "init_received" in timing
    assert "ready_sent" in timing
    assert timing["init_received"] < timing["frontend_done"] - 0.15


def test_background_handshake_cleans_up_on_frontend_exception(monkeypatch):
    _FakeCoreEngineProcManager.instances = []
    _FakeCoreEngineProcManager.timing = {}
    monkeypatch.setattr(
        engine_utils, "CoreEngineProcManager", _FakeCoreEngineProcManager
    )

    parallel_config = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=1,
        data_parallel_size_local=1,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=SimpleNamespace(multimodal_config=None, is_moe=False),
        cache_config=CacheConfig(),
        needs_dp_coordinator=False,
    )
    addresses = EngineZmqAddresses(
        inputs=["ipc:///tmp/fake_in"],
        outputs=["ipc:///tmp/fake_out"],
    )

    with (
        pytest.raises(ValueError, match="broken chat template"),
        engine_utils.launch_core_engines(
            vllm_config,  # type: ignore[arg-type]
            executor_class=object,  # type: ignore[arg-type]
            collect_stats=False,
            addresses=addresses,
            background_handshake=True,
        ),
    ):
        raise ValueError("broken chat template")

    assert len(_FakeCoreEngineProcManager.instances) == 1
    assert _FakeCoreEngineProcManager.instances[0].shutdown_called is True
