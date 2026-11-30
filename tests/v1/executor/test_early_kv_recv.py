# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.v1.executor import early_kv_recv
from vllm.v1.executor.early_kv_recv import (
    EarlyKVLoadSender,
    EarlyKVLoadWorker,
    EarlyKVOutputAggregator,
    EarlyKVRecvReceiver,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput


@dataclass
class _Loads(KVConnectorMetadata):
    req_ids: list[str]


class _LoadingConnector:
    """Loads finish when the test says so."""

    def __init__(self) -> None:
        self.started: list[_Loads] = []
        self.pending: set[str] = set()
        self.done: set[str] = set()
        self.lock = threading.Lock()

    def start_early_load_kv(self, metadata: _Loads) -> None:
        with self.lock:
            self.started.append(metadata)
            self.pending.update(metadata.req_ids)

    def has_pending_recving(self) -> bool:
        return bool(self.pending)

    def poll_finished_recving(self) -> set[str]:
        with self.lock:
            finished = self.pending & self.done
            self.pending -= finished
        return finished


def _wait_for(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def test_early_loads_start_and_report_off_the_rpc_thread(monkeypatch):
    connector = _LoadingConnector()
    monkeypatch.setattr(early_kv_recv, "get_kv_transfer_group", lambda: connector)
    receiver = EarlyKVRecvReceiver()
    sender = EarlyKVLoadSender(num_workers=2)
    workers = [EarlyKVLoadWorker(path, receiver.path, None) for path in sender.paths]
    try:
        sender.send(_Loads(["a", "b"]))
        # Each worker starts the step's loads once.
        _wait_for(lambda: len(connector.started) == 2)
        assert all(loads.req_ids == ["a", "b"] for loads in connector.started)
        assert receiver.drain() == []

        with connector.lock:
            connector.done.add("a")
        reports: list[set[str]] = []

        def reported() -> bool:
            reports.extend(receiver.drain())
            return bool(reports)

        _wait_for(reported)
        assert reports == [{"a"}]
    finally:
        for worker in workers:
            worker.close()
        sender.close()
        receiver.close()


def test_poll_failure_exits_worker():
    # Without a KV connector the poll fails. Exceptions are suppressed so that
    # only os._exit(1) can produce exit code 1.
    code = """
from contextlib import suppress
with suppress(Exception):
    from vllm.v1.executor.early_kv_recv import EarlyKVRecvSender
    from vllm.utils.network_utils import get_open_zmq_ipc_path
    EarlyKVRecvSender(get_open_zmq_ipc_path()).poll()
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 1
    assert "Early KV receive poll failed" in result.stdout + result.stderr


@pytest.mark.parametrize(
    "ordinary_rank,failed,invalid",
    [(None, False, False)]
    + [
        (rank, failed, invalid)
        for rank in (0, 1)
        for failed, invalid in ((False, False), (False, True), (True, False))
    ],
)
def test_early_receives_share_normal_quorum(ordinary_rank, failed, invalid):
    aggregator = EarlyKVOutputAggregator(2)

    def aggregate(kv_output=None):
        output = ModelRunnerOutput([], {}, kv_connector_output=kv_output)
        aggregator.aggregate([output])
        assert output.kv_connector_output is not None
        return output.kv_connector_output

    early = set()
    normal = KVConnectorOutput()
    for rank in range(2):
        if rank == ordinary_rank:
            # A step-output vote: a failure, invalid blocks, or a success that
            # was not reported early.
            normal = aggregate(
                KVConnectorOutput(
                    finished_recving={"request"},
                    failed_recving={"request"} if failed else set(),
                    invalid_block_ids={7} if invalid else set(),
                ),
            )
        else:
            early |= aggregator.add_finished_recving({"request"})
        if rank == 0:
            assert not early and not normal.finished_recving
    # A step without output must keep a deferred vote for the next one.
    assert aggregator.aggregate([None]) is None
    if not normal.finished_recving:
        normal = aggregate()
    # A step output with a vote may carry invalid blocks or a failure that the
    # scheduler has not processed yet, so a receive finishes early only when
    # every worker reported it early.
    assert early == ({"request"} if ordinary_rank is None else set())
    assert (normal.finished_recving or set()) == {"request"} - early
    assert normal.failed_recving == ({"request"} if failed else set())
    assert aggregate().is_empty()
