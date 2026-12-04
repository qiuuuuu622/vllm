# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With `enable_early_recv`, NIXL pulls start as soon as their step is scheduled.

The engine splits the step's pulls, and the heartbeats renewing their leases,
off after schedule(); a worker thread starts them while the workers still run
the steps in flight. The step's own start_load_kv() then skips them, and failed
pulls still complete through step outputs.
"""

import itertools
import threading
import time
from unittest.mock import patch

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlConnector
from vllm.forward_context import ForwardContext
from vllm.v1.executor import early_kv_recv
from vllm.v1.executor.early_kv_recv import (
    EarlyKVLoadSender,
    EarlyKVLoadWorker,
    EarlyKVRecvReceiver,
)
from vllm.v1.request import Request, RequestStatus

from .test_nixl_connector import FakeNixlConnectorWorker, FakeNixlWrapper
from .utils import (
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    maybe_update_block_size,
)

pytestmark = pytest.mark.cpu_test

_REMOTE = FakeNixlConnectorWorker.REMOTE_ENGINE_ID
_BLOCK = maybe_update_block_size(16)
_CTX = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})


class StoreOnlyConnector(KVConnectorBase_V1):
    """A MultiConnector sibling that only saves KV, e.g. to an offload store."""

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


class _ScriptedNixl(FakeNixlWrapper):
    """Reads stay in flight until the test ends them; records posted reads and
    notifications in order."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.states: dict[int, str] = {}
        self.events: list[tuple[str, int | bytes]] = []
        self.released: list[int] = []
        self._handles = itertools.count(1)

    def make_prepped_xfer(self, *args, **kwargs) -> int:
        handle = next(self._handles)
        self.states[handle] = "PROC"
        self.events.append(("read", handle))
        return handle

    def check_xfer_state(self, handle: int) -> str:
        return self.states[handle]

    def release_xfer_handle(self, handle: int) -> None:
        assert self.states[handle] != "PROC", "released an in-flight read"
        self.released.append(handle)

    def send_notif(self, agent_name: str, notif_msg: bytes) -> None:
        self.events.append(("notif", notif_msg))

    @property
    def reads(self) -> list[int]:
        return [handle for _, handle in self.events if isinstance(handle, int)]

    @property
    def done_notifs(self) -> list[bytes]:
        """Notifications that let the producer free the blocks."""
        return [
            msg
            for _, msg in self.events
            if isinstance(msg, bytes) and not msg.startswith(b"HB:")
        ]


class _Decode:
    """The scheduler and one worker connector of a decode engine running
    NixlConnector alone or as the only loading child of a MultiConnector."""

    def __init__(self, multi: bool):
        connectors = [
            {"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
            {
                "kv_connector": "StoreOnlyConnector",
                "kv_role": "kv_producer",
                "kv_connector_module_path": __name__,
            },
        ]
        multi_kwargs = dict(
            kv_connector="MultiConnector",
            kv_connector_extra_config={"connectors": connectors},
        )
        config = create_vllm_config(
            block_size=_BLOCK,
            disable_hybrid_kv_cache_manager=True,
            **(multi_kwargs if multi else {}),
        )
        assert config.kv_transfer_config is not None
        config.kv_transfer_config.enable_early_recv = True
        config.scheduler_config.async_scheduling = True
        kv_cache_config = make_kv_cache_config(block_size=_BLOCK)
        self.scheduler = create_scheduler(
            config,
            num_blocks=kv_cache_config.num_blocks,
            kv_cache_config=kv_cache_config,
        )
        connector_cls = MultiConnector if multi else NixlConnector
        self.connector: KVConnectorBase_V1 = connector_cls(
            config, KVConnectorRole.WORKER, kv_cache_config
        )
        nixl = (
            self.connector._connectors[0]
            if isinstance(self.connector, MultiConnector)
            else self.connector
        )
        assert isinstance(nixl, NixlConnector) and nixl.connector_worker is not None
        worker = FakeNixlConnectorWorker(
            nixl.connector_worker.vllm_config,
            nixl.engine_id,
            hand_shake_latency=0,
            kv_cache_config=kv_cache_config,
        )
        nixl.connector_worker = worker
        # Handshake with the producer before its first pull.
        handshake = worker._ensure_handshake(_REMOTE, "my-host", 1234, tp_size=1)
        assert handshake is not None
        handshake.result()
        _wait_for(lambda: _REMOTE in worker._remote_agents)
        self.nixl: _ScriptedNixl = worker.nixl_wrapper

    def add_requests(self, num_requests: int) -> list[Request]:
        requests = []
        for i in range(1, num_requests + 1):
            request = create_request(
                request_id=i,
                block_size=_BLOCK,
                num_tokens=int(_BLOCK * 2.5),
                do_remote_prefill=True,
            )
            assert request.kv_transfer_params is not None
            request.kv_transfer_params.update(
                remote_engine_id=_REMOTE, remote_block_ids=([1, 2, 3],)
            )
            self.scheduler.add_request(request)
            requests.append(request)
        return requests

    def schedule(self):
        """Schedule a step and split its pulls off, as the engine core does."""
        output = self.scheduler.schedule()
        early = self.scheduler.build_early_kv_load_meta(output)
        assert early is not None
        return output, early

    def run_step(self, output):
        """The worker reaches the step: it starts the step's loads and collects
        the step's transfer results."""
        self.connector.bind_connector_metadata(output.kv_connector_metadata)
        self.connector.start_load_kv(_CTX)
        results = self.connector.get_transfer_results(output.finished_req_ids)
        self.connector.clear_connector_metadata()
        return results


@pytest.fixture(params=[False, True], ids=["nixl", "multi_connector"])
def decode(request, dist_init):
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
        _ScriptedNixl,
    ):
        yield _Decode(multi=request.param)


def _wait_for(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def test_pull_finishes_before_the_workers_reach_its_step(decode):
    """The pull starts when its step is scheduled, so the request runs in the
    next step even though the workers have not reached the first one yet."""
    (request,) = decode.add_requests(1)
    output, early = decode.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    decode.connector.start_early_load_kv(early)
    (read,) = decode.nixl.reads
    # The lease is renewed before the read.
    assert decode.nixl.events == [("notif", b"HB:prefill-1"), ("read", read)]
    assert decode.connector.poll_finished_recving() == set()
    assert not decode.nixl.done_notifs

    decode.nixl.states[read] = "DONE"
    assert decode.connector.poll_finished_recving() == {request.request_id}
    decode.scheduler.add_finished_recving({request.request_id})
    decode.scheduler.schedule()
    assert decode.scheduler.running == [request]

    # The step's own start_load_kv() reads nothing and reports nothing again.
    results = decode.run_step(output)
    assert not results.finished_recving and not results.failed_recving
    # P is told to free its blocks once, after the read.
    assert decode.nixl.events == [
        ("notif", b"HB:prefill-1"),
        ("read", read),
        ("notif", b"prefill-1:1"),
    ]
    assert decode.nixl.released == [read]


@pytest.mark.parametrize("cause", ["read_error", "lease_expired"])
def test_failed_pull_completes_through_the_step(decode, cause):
    """A failed read, or one declined because P's lease ran out, completes
    through the step output, and P is not told to free its blocks."""
    (request,) = decode.add_requests(1)
    assert request.kv_transfer_params is not None
    if cause == "lease_expired":
        request.kv_transfer_params["remote_blocks_expiry_time"] = time.perf_counter()
    output, early = decode.schedule()
    decode.connector.start_early_load_kv(early)
    for read in decode.nixl.reads:
        decode.nixl.states[read] = "ERR"
    assert decode.connector.poll_finished_recving() == set()
    assert not decode.connector.has_pending_recving()

    results = decode.run_step(output)
    assert results.finished_recving == results.failed_recving == {request.request_id}
    (blocks,) = decode.scheduler.kv_cache_manager.get_block_ids(request.request_id)
    assert decode.connector.get_block_ids_with_load_errors() == set(blocks)
    assert not decode.nixl.done_notifs
    assert len(decode.nixl.reads) == (cause == "read_error")
    assert decode.nixl.released == decode.nixl.reads


def test_pulls_of_one_step_report_once_each(decode):
    """Pulls started together complete independently, each exactly once."""
    requests = decode.add_requests(3)
    output, early = decode.schedule()
    assert all(r.status == RequestStatus.WAITING_FOR_REMOTE_KVS for r in requests)
    decode.connector.start_early_load_kv(early)
    done, failed, slow = decode.nixl.reads
    done_id, failed_id, slow_id = (r.request_id for r in requests)
    decode.nixl.states.update({done: "DONE", failed: "ERR"})
    assert decode.connector.poll_finished_recving() == {done_id}

    results = decode.run_step(output)
    assert results.finished_recving == results.failed_recving == {failed_id}

    decode.nixl.states[slow] = "DONE"
    assert decode.connector.poll_finished_recving() == {slow_id}
    assert not decode.connector.get_transfer_results(set()).finished_recving
    assert len(decode.nixl.reads) == 3
    assert sorted(decode.nixl.released) == [done, failed, slow]
    assert decode.nixl.done_notifs == [b"prefill-1:1", b"prefill-3:1"]


def test_side_channel_starts_and_reports_pulls(decode, monkeypatch):
    """Over the engine's side channel, a worker thread starts the step's pulls
    and reports them while the worker runs the step concurrently."""
    monkeypatch.setattr(
        early_kv_recv, "get_kv_transfer_group", lambda: decode.connector
    )
    requests = decode.add_requests(4)
    output, early = decode.schedule()
    receiver = EarlyKVRecvReceiver()
    sender = EarlyKVLoadSender(num_workers=1)
    side = EarlyKVLoadWorker(sender.paths[0], receiver.path, None)
    try:
        sender.send(early)
        _wait_for(lambda: len(decode.nixl.reads) == 4)
        assert not decode.run_step(output).finished_recving
        for read in decode.nixl.reads:
            decode.nixl.states[read] = "DONE"
        reports: list[set[str]] = []

        def all_reported() -> bool:
            reports.extend(receiver.drain())
            return sum(map(len, reports)) >= len(requests)

        _wait_for(all_reported)
        assert set().union(*reports) == {r.request_id for r in requests}
        assert sum(map(len, reports)) == len(requests)
        assert len(decode.nixl.reads) == 4
    finally:
        side.close()
        sender.close()
        receiver.close()


def test_step_waits_for_a_poll_in_progress(decode):
    """The worker thread's poll and the step's result collection share the
    receive state, so the step waits for a poll in progress."""
    (request,) = decode.add_requests(1)
    decode.run_step(decode.scheduler.schedule())
    (read,) = decode.nixl.reads
    decode.nixl.states[read] = "DONE"
    polling, release = threading.Event(), threading.Event()
    check_xfer_state = decode.nixl.check_xfer_state

    def blocking_check(handle: int) -> str:
        polling.set()
        assert release.wait(10)
        return check_xfer_state(handle)

    decode.nixl.check_xfer_state = blocking_check  # type: ignore[method-assign]
    polled: list[set[str]] = []
    collected = []
    poller = threading.Thread(
        target=lambda: polled.append(decode.connector.poll_finished_recving())
    )
    step = threading.Thread(
        target=lambda: collected.append(decode.connector.get_transfer_results(set()))
    )
    poller.start()
    assert polling.wait(10)
    step.start()
    step.join(0.2)
    assert step.is_alive()
    release.set()
    poller.join(10)
    step.join(10)
    assert polled == [{request.request_id}]
    assert not collected[0].finished_recving
