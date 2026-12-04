# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Start KV loads when their step is scheduled and report them once complete,
ahead of the step outputs."""

import os
import pickle
import shutil
import tempfile
import threading
import time
from itertools import chain

import msgspec
import torch
import zmq

import vllm.envs as envs
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_zmq_ipc_path, make_zmq_socket
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

logger = init_logger(__name__)

# Interval between polls while the worker waits for its next RPC.
_POLL_INTERVAL_S = 0.0002
# Without a step RPC for this long the engine is idle or paused: stop polling
# and let the worker block in dequeue().
_ACTIVE_WINDOW_S = 1.0
# Interval between polls on the early-load thread while its loads are pending.
_EARLY_LOAD_POLL_INTERVAL_MS = 1


class EarlyKVOutputAggregator(KVOutputAggregator):
    """Also counts receives that workers report between step outputs."""

    def __init__(self, expected_finished_count: int) -> None:
        super().__init__(expected_finished_count)
        # Unfinished receives with a vote from a step output.
        self._step_output_recving = set[str]()

    def aggregate(
        self, outputs: list[ModelRunnerOutput | None], output_rank: int = 0
    ) -> ModelRunnerOutput | None:
        voted = {
            req_id
            for kv_output in chain(
                self._salvaged_outputs,
                (o.kv_connector_output for o in outputs if o is not None),
            )
            if kv_output is not None
            for req_id in kv_output.finished_recving or ()
        }
        output = super().aggregate(outputs, output_rank)
        if output is not None:
            self._step_output_recving = {
                req_id
                for req_id in self._step_output_recving | voted
                if req_id in self._recv_remaining_count
            }
        return output

    def add_finished_recving(self, req_ids: set[str]) -> set[str]:
        """Count one worker's report and return the requests now finished.

        Each worker reports a load once, so votes are not deduplicated.
        """
        deferred = req_ids & (self._failed_recving_pending | self._step_output_recving)
        if deferred:
            # Complete through a later step output, so the scheduler sees the
            # failure or invalid blocks first.
            self._defer_kv_connector_outputs(
                [KVConnectorOutput(finished_recving=deferred)]
            )
        finished = set[str]()
        self._count_finished(req_ids - deferred, self._recv_remaining_count, finished)
        return finished


class EarlyKVRecvReceiver:
    """Engine end: receives the workers' reports."""

    def __init__(self) -> None:
        self.path = get_open_zmq_ipc_path()
        self._socket = make_zmq_socket(zmq.Context.instance(), self.path, zmq.PULL)
        self._decoder = msgspec.msgpack.Decoder(list[str])

    def drain(self) -> list[set[str]]:
        """Pending reports, one per worker poll; each is a separate vote."""
        notifications: list[set[str]] = []
        while True:
            try:
                message = self._socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                return notifications
            notifications.append(set(self._decoder.decode(message)))

    def close(self) -> None:
        self._socket.close(linger=0)


class EarlyKVRecvSender:
    """Worker end: polls the KV connector between RPCs."""

    def __init__(self, path: str) -> None:
        self._socket = make_zmq_socket(zmq.Context.instance(), path, zmq.PUSH)
        self._last_step_rpc = time.monotonic()
        self._next_poll = 0.0

    def step_rpc_done(self) -> None:
        """Record that an `execute_model` or `sample_tokens` RPC finished."""
        self._last_step_rpc = time.monotonic()

    def wait_for_poll(self, rpc_mq: MessageQueue) -> bool:
        """Spin until the next poll is due and return True.

        Return False as soon as an RPC is queued, or immediately when no step
        RPC arrived recently or no receive is pending.
        """
        if (
            time.monotonic() - self._last_step_rpc > _ACTIVE_WINDOW_S
            or not has_kv_transfer_group()
            or not get_kv_transfer_group().has_pending_recving()
        ):
            return False
        rpc_mq.spin_until_readable((), self._next_poll)
        return not (rpc_mq.shutting_down or rpc_mq.readable())

    def poll(self) -> None:
        """Send completed receives; let the worker monitor handle fatal errors."""
        try:
            with torch.inference_mode():
                req_ids = get_kv_transfer_group().poll_finished_recving()
            if req_ids:
                self._socket.send(msgspec.msgpack.encode(list(req_ids)))
        except Exception:
            logger.exception("Early KV receive poll failed")
            # Wake the monitor even while the engine is paused. Receive state
            # may already be lost; neither a later RPC nor a retry can recover it.
            os._exit(1)
        finally:
            # Measured from the end of a poll, so long polls do not run back
            # to back.
            self._next_poll = time.monotonic() + _POLL_INTERVAL_S

    def close(self) -> None:
        self._socket.close(linger=0)


class EarlyKVLoadSender:
    """Engine end: sends each step's early loads to every local worker.

    Workers unpickle the messages, so the sockets live in a directory only
    this user can enter.
    """

    def __init__(self, num_workers: int) -> None:
        self._dir = tempfile.mkdtemp(
            prefix="vllm-early-kv-", dir=envs.VLLM_RPC_BASE_PATH
        )
        self.paths = [f"ipc://{self._dir}/{rank}" for rank in range(num_workers)]
        context = zmq.Context.instance()
        self._sockets = [
            make_zmq_socket(context, path, zmq.PUSH, linger=0) for path in self.paths
        ]

    def send(self, metadata: KVConnectorMetadata) -> None:
        message = pickle.dumps(metadata, protocol=pickle.HIGHEST_PROTOCOL)
        for socket in self._sockets:
            socket.send(message, copy=False)

    def close(self) -> None:
        for socket in self._sockets:
            socket.close(linger=0)
        shutil.rmtree(self._dir, ignore_errors=True)


class EarlyKVLoadWorker:
    """Worker end: a thread starts early loads and reports finished loads.

    The RPC thread may still be running earlier steps' RPCs; loads started or
    polled there would wait for them.
    """

    def __init__(
        self, load_path: str, recv_path: str, device: torch.device | None
    ) -> None:
        # A private context: terminating it interrupts the thread's poll.
        self._context = zmq.Context()
        loads = make_zmq_socket(self._context, load_path, zmq.PULL, linger=0)
        reports = make_zmq_socket(self._context, recv_path, zmq.PUSH, linger=0)
        # The thread owns the sockets from here on.
        self._thread = threading.Thread(
            target=self._run,
            args=(loads, reports, device),
            daemon=True,
            name="EarlyKVLoad",
        )
        self._thread.start()

    @staticmethod
    def _run(
        loads: zmq.Socket, reports: zmq.Socket, device: torch.device | None
    ) -> None:
        try:
            if device is not None:
                current_platform.set_device(device)
            with torch.inference_mode():
                EarlyKVLoadWorker._serve(loads, reports)
        except zmq.ContextTerminated:
            pass
        except Exception:
            logger.exception("Early KV load failed")
            # Loads or their reports may be lost; requests would wait forever.
            os._exit(1)
        finally:
            loads.close(linger=0)
            reports.close(linger=0)

    @staticmethod
    def _serve(loads: zmq.Socket, reports: zmq.Socket) -> None:
        # Unset until the connector starts early loads; it then polls too.
        connector: KVConnectorBase | None = None
        while True:
            pending = connector is not None and connector.has_pending_recving()
            if loads.poll(_EARLY_LOAD_POLL_INTERVAL_MS if pending else None):
                metadata = pickle.loads(loads.recv(copy=False).buffer)
                connector = get_kv_transfer_group()
                connector.start_early_load_kv(metadata)
                pending = True
            if pending:
                assert connector is not None
                if req_ids := connector.poll_finished_recving():
                    reports.send(msgspec.msgpack.encode(list(req_ids)))

    def close(self) -> None:
        self._context.term()
        self._thread.join()
