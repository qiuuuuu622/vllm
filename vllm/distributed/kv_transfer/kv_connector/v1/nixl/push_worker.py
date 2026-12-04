# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific (WRITE) worker-side logic for the NIXL connector.

A dedicated `nixl-push-writer` thread owns all push-related NIXL ops:
calls `get_new_notifs` (routing PUSH_REG internally; HB / completion
notifs are forwarded to the engine main thread), sends PUSH_REG via
`send_notif`, matches D registrations with P finished blocks, and
issues WRITE transfers via `make_prepped_xfer` / `transfer`.

The engine main thread feeds the writer through queues:
`_reg_send_inbox` (D-side regs to send), `_finished_blocks_inbox`
(P-side blocks from metadata) and `_pending_completion_notifs`
(non-PUSH_REG notifs forwarded back for HB / completion accounting).
The handshake-completion callback feeds `_deferred_push_inbox` with
matched pushes whose P→D handshake has finished so the writer can
(re-)issue the WRITE without ever blocking on the network.

Wake model: the writer self-polls every
`_PUSH_WRITER_POLL_INTERVAL_MS` while there is active push/recv state that
needs UCX progress under `num_threads=0`: unmatched `_push_finished_blocks`
(waiting for a D PUSH_REG notif), in-flight outbound WRITE handles in
`_sending_transfers`, or active D-side receives (`_has_active_recvs`). All
other wakeups are event-driven: the engine main thread sets
`_push_writer_wake` from `start_load_kv` (when handing it new work) and from
`get_transfer_results` (so each engine step gives the writer a chance to drain
NIXL notifs); the handshake-completion callback sets the same event after a
deferred PUSH_REG send or a deferred push WRITE has been queued. Completed
WRITE handles are polled on the writer thread and forwarded to the main thread
via `_completed_push_inbox` so `xfer_stats` mutations remain main-thread-only.
When a request's lease expires (the base worker reports it via `done_sending`)
or the WRITE completes, `get_transfer_results` enqueues an eviction onto
`_evict_finished_inbox` so the writer drops any leftover
`_push_finished_blocks` / `_pending_d_registrations` and parks when idle.
"""

import queue
import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HB_NOTIF_PREFIX,
    PUSH_REG_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlPushChunkJob,
    RemoteMeta,
    ReqId,
    ReqMeta,
    TransferHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
    _is_attention_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import get_base_request_id
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Writer-thread poll cadence while there is in-flight push state. When
# fully idle, the writer blocks on a wake event signalled by the engine
# main thread (start_load_kv / get_finished). Smaller -> lower latency
# while active, slightly more CPU.
_PUSH_WRITER_POLL_INTERVAL_MS = 1.0
# Interval (s) between warnings about expired leases held for in-flight WRITEs.
_HELD_LEASE_WARNING_INTERVAL_S = 30.0


@dataclass
class _ChunkRequestState:
    # Jobs not finished yet.
    pending_jobs: int = 0
    # A job was not written to D.
    failed: bool = False
    # The WRITE of the last prompt block, which carries the completion
    # notification, was submitted.
    notified: bool = False
    # Set once the request's state is dropped; its remaining jobs are skipped.
    retired: bool = False
    # D's registration, taken from the pending ones once a job finds it.
    reg_data: dict[str, Any] | None = None
    # Set once the request finishes; its hand-off waits for pending jobs.
    finished_blocks: BlockIds | None = None


@dataclass
class _ChunkTask:
    job: NixlPushChunkJob
    event: torch.Event
    state: _ChunkRequestState
    # The P->D handshake the job waits for; each job tries it once.
    handshake: Future | None = None


@dataclass
class _ChunkRetirement:
    """Preempted and aborted requests whose chunk jobs are dropped. `done`
    is set once none of their WRITEs is in flight."""

    preempted: set[ReqId]
    aborted: set[ReqId]
    done: threading.Event = field(default_factory=threading.Event)


class NixlPushConnectorWorker(NixlBaseConnectorWorker):
    """Push-specific (WRITE) worker logic. See module docstring."""

    # Distinguishes push from pull in the NIXL compatibility hash.
    _TRANSFER_MODE: str = "push"

    # With UCX worker threads, posting a large WRITE waits on them.
    _DEFAULT_NUM_THREADS: int = 0

    _supports_pp_hma = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)

        # Heartbeat handshakes to a PP-sharded producer must be notif-only,
        # like the PUSH_REG path.
        self._hb_handshake_notif_only = True

        # Push-specific state.
        # P-side: outgoing WRITE handles awaiting completion, keyed by
        # request_id. Mutated by writer (submit) and main thread
        # (`_pop_done_transfers`); guarded by
        # `_sending_transfers_lock`.
        self._sending_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        self._send_failures: set[ReqId] = set()
        self._sending_transfers_lock = threading.Lock()

        # Writer-thread owned matching state.
        # P-side: finished request blocks received from scheduler metadata
        # that have not yet been matched with an incoming D registration.
        self._push_finished_blocks: dict[ReqId, BlockIds] = {}
        # P-side: D registrations received via NIXL notification that have
        # not yet been matched with a finished P request.
        self._pending_d_registrations: dict[ReqId, dict[str, Any]] = {}
        # Requests being submitted or with WRITEs in flight -> destination
        # engine. Guarded by `_sending_transfers_lock`.
        self._inflight_pushes: dict[ReqId, EngineId] = {}
        self._next_held_lease_check = 0.0

        # Cross-thread channels.
        self._reg_send_inbox: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._finished_blocks_inbox: queue.Queue[tuple[str, BlockIds]] = queue.Queue()
        self._pending_completion_notifs: queue.Queue[bytes] = queue.Queue()
        # Main thread → writer: req_ids whose lease has expired or whose
        # WRITE has completed. Writer drops them from
        # `_push_finished_blocks` so an unmatched entry doesn't keep the
        # writer busy-polling forever.
        self._evict_finished_inbox: queue.Queue[str] = queue.Queue()
        # Handshakes that have just completed and are ready for the WRITE on wthread
        self._deferred_push_inbox = queue.Queue[tuple[str, BlockIds, dict[str, Any]]]()
        # Writer → main thread: completed/failed WRITE batches whose telemetry
        # and xfer_stats updates must run on the main thread (xfer_stats is not
        # synchronized with get_kv_connector_stats).
        self._completed_push_inbox: queue.Queue[
            tuple[set[ReqId], set[ReqId], list[Any], int]
        ] = queue.Queue()
        # True while D-side receives await completion notifs so the writer
        # keeps driving UCX progress with num_threads=0.
        self._has_active_recvs: bool = False
        # WRITE handles the writer saw fail but could not release. The main
        # thread's per-step `_pop_done_transfers` retries their release; the
        # writer skips them so a failure is not recounted every poll.
        self._writer_failed_handles: set[TransferHandle] = set()

        # Wake signal from engine main thread (start_load_kv / get_finished).
        # Writer self-polls at _PUSH_WRITER_POLL_INTERVAL_MS while it has
        # active in-flight state; otherwise it blocks until signalled.
        self._push_writer_wake = threading.Event()

        self._push_writer_stop = threading.Event()
        self._push_writer_thread: threading.Thread | None = None

        extra_config = self.kv_transfer_config.kv_connector_extra_config
        self._chunked_push = bool(
            extra_config.get("enable_chunked_push", False)
            and self.kv_transfer_config.kv_role == "kv_producer"
            and not self.use_host_buffer
            and self.pp_size == 1
            and self.pcp_size == 1
            and self.dcp_size == 1
        )
        # The main thread hands jobs and retirements to the writer through
        # this queue; the chunk state below belongs to the writer.
        self._chunk_job_inbox: queue.Queue[
            tuple[NixlPushChunkJob, torch.Event] | _ChunkRetirement
        ] = queue.Queue()
        self._chunk_deferred: list[_ChunkTask] = []
        self._chunk_retirements: list[_ChunkRetirement] = []
        self._chunk_states: dict[ReqId, _ChunkRequestState] = {}
        self._chunk_transfers: dict[str, list[TransferHandle]] = {}
        self._chunk_transfer_tasks: dict[str, _ChunkTask] = {}
        self._chunk_failed_handles: set[TransferHandle] = set()
        self._next_chunk_transfer_id = 0
        # Active chunk WRITEs (transfer_id -> (req_id, decode_engine_id)),
        # guarded by `_sending_transfers_lock` so lease reaping and
        # stale-engine eviction wait for in-flight chunk WRITEs.
        self._inflight_chunk_transfers: dict[str, tuple[ReqId, EngineId]] = {}

    def _validate_remote_parallel_config(
        self, agent_metadata: NixlAgentMetadata
    ) -> None:
        super()._validate_remote_parallel_config(agent_metadata)
        local = (self.block_size, self._physical_blocks_per_logical_kv_block)
        remote = (
            agent_metadata.block_size,
            agent_metadata.physical_blocks_per_logical_kv_block,
        )
        if local != remote:
            raise NotImplementedError(
                "NixlPushConnector requires identical P/D block sizes. Kernel "
                "block size and kernel blocks per logical block: local "
                f"{local}, remote engine {agent_metadata.engine_id} {remote}."
            )

    # --- Lifecycle ----------------------------------------------------- #

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor"]):
        super().register_kv_caches(kv_caches)
        if self._mixed_mem_types:
            raise NotImplementedError(
                "NixlPushConnector does not support mixed-memory KV caches"
            )
        if self._push_writer_thread is None:
            self._push_writer_thread = threading.Thread(
                target=self._push_writer_loop,
                daemon=True,
                name="nixl-push-writer",
            )
            self._push_writer_thread.start()
            logger.info("nixl-push-writer thread started (rank=%d)", self.tp_rank)

    def _validate_remote_agent_handshake(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
        local_region_ids: Sequence[int] | None = None,
    ) -> None:
        super()._validate_remote_agent_handshake(
            nixl_agent_meta, remote_tp_size, remote_dcp_size, local_region_ids
        )
        assert self.transfer_topo is not None
        if self.dcp_size != remote_dcp_size:
            # Equal shards pair rank to rank and block to block, like no DCP.
            raise NotImplementedError(
                "NIXL push mode requires the same DCP size on both sides: "
                f"local={self.dcp_size}, remote={remote_dcp_size}."
            )
        if (
            self._head_sharded_draft_regions
            and self.transfer_topo.tp_size != remote_tp_size
        ):
            raise NotImplementedError(
                "NIXL push mode does not support a head-sharded draft's KV "
                "under an MLA target with heterogeneous TP. Use pull mode."
            )

    def shutdown(self) -> None:
        self._push_writer_stop.set()
        # Unblock the writer if it's waiting in the no-active-state branch.
        self._push_writer_wake.set()
        if self._push_writer_thread is not None:
            self._push_writer_thread.join(timeout=2)
            self._push_writer_thread = None
        self._has_active_recvs = False
        while True:
            try:
                self._completed_push_inbox.get_nowait()
            except queue.Empty:
                break
        with self._sending_transfers_lock:
            for handles in self._sending_transfers.values():
                for handle in handles:
                    self.nixl_wrapper.release_xfer_handle(handle)
            self._sending_transfers.clear()
            self._send_failures.clear()
            self._inflight_pushes.clear()
            self._inflight_chunk_transfers.clear()
        for handles in self._chunk_transfers.values():
            for handle in handles:
                self.nixl_wrapper.release_xfer_handle(handle)
        self._chunk_transfers.clear()
        self._chunk_transfer_tasks.clear()
        self._chunk_failed_handles.clear()
        super().shutdown()

    # --- Engine-main-thread entry point -------------------------------- #

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Pre-process metadata; defer NIXL ops to the writer thread."""
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            self._step_housekeeping()
            return

        # D-side: track reqs waiting for P to push.
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_logical_kv_block
            )
            assert meta.remote is not None
            remote_engine_id = meta.remote.engine_id
            # Update last activity from this remote (same as pull), but only for
            # an already-connected engine so we never leave an _engine_last_active
            # entry without a _remote_agents entry (breaks _cleanup_remote_engine).
            if remote_engine_id in self._remote_agents:
                self._engine_last_active[remote_engine_id] = time.perf_counter()

            logger.debug(
                "start_load_kv (push) for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            self._recving_metadata[req_id] = meta
        if metadata.reqs_to_recv:
            self._has_active_recvs = True
            self._push_writer_wake.set()

        # --- D-side: registrations to send to P via NIXL ---
        if metadata.push_registrations:
            for req_id, reg_data in metadata.push_registrations.items():
                self._reg_send_inbox.put((req_id, reg_data))
            self._push_writer_wake.set()

        # Batch + lease tracking (same as pull).
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            assert req_id not in self._reqs_to_send
        # Rebase scheduler-clock deadlines onto this worker's clock — see the
        # equivalent block in pull_worker.start_load_kv for the rationale.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        # Heartbeats still leave from the main thread (base worker behaviour).
        self._send_heartbeats(metadata)

        # --- P-side: newly finished blocks awaiting a D registration match ---
        # After lease tracking, so the writer can tell a released request.
        if metadata.push_finished_blocks:
            for req_id, block_ids in metadata.push_finished_blocks.items():
                self._finished_blocks_inbox.put((req_id, block_ids))
            self._push_writer_wake.set()

        self._step_housekeeping()

    def finish_chunk_step(self, metadata: NixlConnectorMetadata) -> None:
        """Publish this step's chunk jobs after model execution is enqueued."""
        if not self._chunked_push or not metadata.push_chunk_jobs:
            return
        event = torch.Event()
        event.record()
        for job in metadata.push_chunk_jobs:
            self._chunk_job_inbox.put((job, event))
        self._push_writer_wake.set()

    def handle_preemptions(self, metadata: NixlConnectorMetadata) -> None:
        """Have the writer drop the chunk jobs of preempted and aborted
        requests, and wait until none of their WRITEs is in flight, so the
        blocks are not overwritten while being read. A preempted request
        pushes its prompt again from the first block once recomputed, unless
        its last chunk already handed it off to D."""
        if not self._chunked_push or not (
            metadata.push_chunk_preemptions or metadata.reqs_not_processed
        ):
            return
        retirement = _ChunkRetirement(
            set(metadata.push_chunk_preemptions), set(metadata.reqs_not_processed)
        )
        self._chunk_job_inbox.put(retirement)
        self._push_writer_wake.set()
        if not retirement.done.wait(self._lease_extension):
            logger.error(
                "NIXL chunk WRITEs of requests %s did not complete within %ds; "
                "their blocks may be reused while still being read.",
                retirement.preempted | retirement.aborted,
                self._lease_extension,
            )

    # --- Writer thread ------------------------------------------------- #

    def _poll_sending_transfers_on_writer(self) -> bool:
        """Poll in-flight WRITE handles on the writer thread so UCX progresses
        outbound RDMA WRITEs even while the engine main thread is busy in a
        forward step (required under `_DEFAULT_NUM_THREADS = 0`).

        Completed requests remain in `_inflight_pushes` until
        `get_transfer_results` drains `_completed_push_inbox` on the main
        thread, preventing lease reaping or engine eviction from racing ahead
        of completion reporting.

        Returns True while any WRITE handles remain in flight.
        """
        done_req_ids: set[ReqId] = set()
        failed_req_ids: set[ReqId] = set()
        telemetries: list[Any] = []
        failed_transfers = 0

        with self._sending_transfers_lock:
            if not self._sending_transfers:
                self._writer_failed_handles.clear()
                return False
            self._writer_failed_handles.intersection_update(
                h for hs in self._sending_transfers.values() for h in hs
            )
            for req_id, handles in list(self._sending_transfers.items()):
                in_progress: list[TransferHandle] = []
                for handle in handles:
                    if handle in self._writer_failed_handles:
                        in_progress.append(handle)
                        continue
                    try:
                        xfer_state = self.nixl_wrapper.check_xfer_state(handle)
                        if xfer_state == "DONE":
                            telemetries.append(
                                self.nixl_wrapper.get_xfer_telemetry(handle)
                            )
                            self.nixl_wrapper.release_xfer_handle(handle)
                        elif xfer_state == "PROC":
                            in_progress.append(handle)
                        else:
                            self._log_failure(
                                failure_type="transfer_failed",
                                req_id=req_id,
                                xfer_state=xfer_state,
                            )
                            failed_transfers += 1
                            failed_req_ids.add(req_id)
                            if not self._try_release_xfer_handle(req_id, handle):
                                self._writer_failed_handles.add(handle)
                                in_progress.append(handle)
                    except Exception as e:
                        self._log_failure(
                            failure_type="transfer_exception",
                            req_id=req_id,
                            error=e,
                        )
                        failed_transfers += 1
                        failed_req_ids.add(req_id)
                        if not self._try_release_xfer_handle(req_id, handle):
                            self._writer_failed_handles.add(handle)
                            in_progress.append(handle)

                if not in_progress:
                    done_req_ids.add(req_id)
                    del self._sending_transfers[req_id]
                else:
                    self._sending_transfers[req_id] = in_progress

            if done_req_ids or failed_req_ids or telemetries or failed_transfers:
                self._completed_push_inbox.put(
                    (done_req_ids, failed_req_ids, telemetries, failed_transfers)
                )
            return bool(self._sending_transfers)

    def _push_writer_loop(self) -> None:
        sleep_s = _PUSH_WRITER_POLL_INTERVAL_MS / 1000.0

        while not self._push_writer_stop.is_set():
            # Clear before draining so a concurrent producer setting the event
            # after we drain an inbox wakes the next wait instead of being lost.
            self._push_writer_wake.clear()
            has_inflight_writes = False
            try:
                # 1. D registrations to send.
                while True:
                    try:
                        rid, rd = self._reg_send_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._send_registration_to_p(rid, rd)

                # 2. Deferred P→D pushes whose handshake just completed; do xfer now
                while True:
                    try:
                        rid, blocks, rd = self._deferred_push_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._do_start_push_kv(rid, blocks, rd)

                # 3. P-side finished blocks; match against pending regs.
                while True:
                    try:
                        rid, blocks = self._finished_blocks_inbox.get_nowait()
                    except queue.Empty:
                        break
                    if self._chunked_push and self._set_chunk_finished(rid, blocks):
                        continue
                    matched = self._pop_matching_registration(rid)
                    if matched is not None:
                        self._do_start_push_kv(rid, blocks, matched)
                    else:
                        self._push_finished_blocks[rid] = blocks

                # 3b. Evict finished blocks for requests that have either
                # completed (WRITE acknowledged) or whose lease expired
                # without a D registration.  Drop pending registrations
                # for the same reason so we don't leak state.
                while True:
                    try:
                        rid = self._evict_finished_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._push_finished_blocks.pop(rid, None)
                    self._pending_d_registrations.pop(rid, None)
                    if self._chunked_push:
                        self._drop_chunk_request(rid)

                # 4. NIXL notifs: route PUSH_REG; forward the rest.
                for notifs in self.nixl_wrapper.get_new_notifs().values():
                    for notif in notifs:
                        if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                            self._handle_push_reg_notif(notif)
                        else:
                            self._pending_completion_notifs.put(notif)

                # 4b. Chunked push progression (submit, poll, hand-off).
                if self._chunked_push:
                    self._process_chunk_jobs()
                    self._poll_chunk_transfers()
                    self._process_chunk_handoffs()

                # 5. Drive UCX progress and reap completed outbound WRITEs.
                has_inflight_writes = self._poll_sending_transfers_on_writer()
            except Exception:
                logger.exception("nixl-push-writer error; continuing")
                with self._sending_transfers_lock:
                    has_inflight_writes = bool(self._sending_transfers)

            # Self-poll while unmatched P blocks, in-flight WRITEs, active
            # D receives, or chunked push tasks require UCX progress under
            # num_threads=0; park when idle.
            if (
                self._push_finished_blocks
                or has_inflight_writes
                or self._has_active_recvs
                or (
                    self._chunked_push
                    and (
                        self._chunk_deferred
                        or self._chunk_transfers
                        or self._chunk_retirements
                    )
                )
            ):
                self._push_writer_stop.wait(timeout=sleep_s)
            elif not self._push_writer_stop.is_set():
                self._push_writer_wake.wait()

    def _handle_push_reg_notif(self, notif: bytes) -> None:
        try:
            reg_data = msgspec.msgpack.decode(notif[len(PUSH_REG_NOTIF_PREFIX) :])
        except Exception:
            logger.exception("Failed to decode PUSH_REG notification payload")
            return
        rid = reg_data.get("request_id") if isinstance(reg_data, dict) else None
        if not isinstance(rid, str):
            logger.warning("PUSH_REG notif missing request_id; dropping")
            return

        match = self._pop_matching_finished_blocks(rid)
        if match is not None:
            fin_id, blocks = match
            self._do_start_push_kv(fin_id, blocks, reg_data)
        else:
            self._pending_d_registrations[rid] = reg_data

    def _chunk_path_supported(
        self, job: NixlPushChunkJob, reg_data: dict[str, Any]
    ) -> bool:
        remote = self._as_grouped_block_ids(reg_data["local_block_ids"])
        engine_id = reg_data["decode_engine_id"]
        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        if (
            remote_info.remote_tp_size != self.world_size
            or remote_info.remote_dcp_size != 1
        ):
            logger.warning_once(
                "NIXL chunked push needs a decode engine with the prefill TP "
                "size %d and DCP=1, but decode engine %s has TP=%d, DCP=%d. "
                "Falling back to whole-request push.",
                self.world_size,
                engine_id,
                remote_info.remote_tp_size,
                remote_info.remote_dcp_size,
            )
            return False
        if len(job.block_ranges) != len(remote):
            return False
        # The slices in _chunk_block_ranges need D's blocks to fit the prompt.
        return all(
            block_range[1] >= len(ids)
            for block_range, ids in zip(job.block_ranges, remote, strict=True)
            if block_range is not None
        )

    def _drop_chunk_request(self, req_id: ReqId) -> None:
        """Drop the request's chunk state; its remaining jobs are skipped."""
        if (state := self._chunk_states.pop(req_id, None)) is not None:
            state.retired = True

    def _restart_chunk_request(self, req_id: ReqId) -> None:
        """Drop the request's chunk jobs; its recomputed prompt is pushed again
        to the same D blocks."""
        reg_data = self._chunk_states[req_id].reg_data
        self._drop_chunk_request(req_id)
        self._chunk_states[req_id] = _ChunkRequestState(reg_data=reg_data)

    def _take_chunk_inbox(self) -> None:
        while True:
            try:
                item = self._chunk_job_inbox.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, _ChunkRetirement):
                for req_id in item.aborted:
                    self._drop_chunk_request(req_id)
                for req_id in item.preempted:
                    state = self._chunk_states.get(req_id)
                    if state is not None and not state.notified:
                        self._restart_chunk_request(req_id)
                self._chunk_retirements.append(item)
                continue
            # Queued in order, so a retirement drops only earlier jobs.
            job, event = item
            state = self._chunk_states.setdefault(job.request_id, _ChunkRequestState())
            if state.notified:
                # Handed off before a preemption; the recompute is not sent.
                continue
            state.pending_jobs += 1
            self._chunk_deferred.append(_ChunkTask(job, event, state))

    def _process_chunk_jobs(self) -> None:
        self._take_chunk_inbox()
        # Taken out first, so that a failure midway cannot submit a job again;
        # the jobs it drops leave their request to the lease.
        tasks, self._chunk_deferred = self._chunk_deferred, []
        for task in tasks:
            job, state = task.job, task.state
            if state.retired:
                continue
            # D decodes once the completion notification arrives, so it must
            # follow all of the request's data. It rides on the WRITE of the
            # last block, submitted once every earlier WRITE of the request
            # has completed; if one failed, the request is pushed whole when it
            # finishes.
            last = job.last
            if last and state.pending_jobs > 1:
                self._chunk_deferred.append(task)
                continue

            if state.reg_data is None:
                state.reg_data = self._pop_matching_registration(job.request_id)
            reg_data = state.reg_data
            if reg_data is None:
                self._chunk_deferred.append(task)
                continue
            handshake = task.handshake or self._ensure_handshake(
                reg_data["decode_engine_id"],
                reg_data["decode_host"],
                reg_data["decode_port"],
                reg_data["decode_tp_size"],
            )
            if handshake is not None and not handshake.done():
                task.handshake = handshake
                self._chunk_deferred.append(task)
                continue
            if handshake is not None and handshake.exception() is not None:
                # Not retried, as for a whole-request push.
                self._finish_chunk_job(task, failed=True)
                continue
            if not task.event.query():
                self._chunk_deferred.append(task)
                continue
            if not self._chunk_path_supported(job, reg_data):
                self._finish_chunk_job(task, failed=True)
                continue

            handles: list[TransferHandle] = []
            failed = False
            notify = last and not state.failed
            try:
                handles = self._submit_chunk_job(job, reg_data, notify=notify)
            except Exception:
                logger.exception(
                    "NIXL chunk push submission failed for %s", job.request_id
                )
                failed = True
            with self._sending_transfers_lock:
                if job.request_id in self._send_failures:
                    self._send_failures.discard(job.request_id)
                    failed = True
            if handles:
                state.failed |= failed
                state.notified = notify
                transfer_id = f"{job.request_id}:{self._next_chunk_transfer_id}"
                self._next_chunk_transfer_id += 1
                self._chunk_transfers[transfer_id] = handles
                self._chunk_transfer_tasks[transfer_id] = task
                with self._sending_transfers_lock:
                    self._inflight_chunk_transfers[transfer_id] = (
                        job.request_id,
                        reg_data["decode_engine_id"],
                    )
            else:
                self._finish_chunk_job(task, failed=failed)

    def _submit_chunk_job(
        self,
        job: NixlPushChunkJob,
        reg_data: dict[str, Any],
        *,
        notify: bool,
    ) -> list[TransferHandle]:
        """WRITE the job's full-attention blocks that fall in D's uncached
        suffix and its state blocks, with the request's completion notification
        if `notify`."""
        # Keep the engine alive while it receives pushes, as _do_start_push_kv
        # does.
        self._engine_last_active[reg_data["decode_engine_id"]] = time.perf_counter()
        remote_groups = self._as_grouped_block_ids(reg_data["local_block_ids"])
        local: list[list[int]] = []
        remote: list[list[int]] = []
        for local_ids, block_range, remote_ids in zip(
            job.block_ids, job.block_ranges, remote_groups, strict=True
        ):
            if block_range is None:
                # State blocks, in the last job only, are paired with D's as in
                # a whole-request push.
                local.append(local_ids)
                remote.append(list(remote_ids) if local_ids else [])
            elif (
                ranges := self._chunk_block_ranges(
                    block_range[0],
                    block_range[0] + len(local_ids),
                    block_range[1],
                    len(remote_ids),
                )
            ) is None:
                local.append([])
                remote.append([])
            else:
                local_range, remote_range = ranges
                local.append(local_ids[local_range])
                remote.append(list(remote_ids[remote_range]))
        if not any(local):
            return []

        physical_local = self._logical_to_kernel_block_ids(
            tuple(local), self._physical_blocks_per_logical_kv_block
        )
        push_meta = ReqMeta(
            local_block_ids=tuple(local),
            local_physical_block_ids=physical_local,
            tp_size=self.world_size,
            remote=RemoteMeta(
                block_ids=tuple(remote),
                host="",
                port=0,
                engine_id=reg_data["decode_engine_id"],
                request_id=reg_data["request_id"],
            ),
        )
        return self._xfer_blocks_for_req(
            req_id=job.request_id,
            meta=push_meta,
            notif_msg=None if notify else b"",
            track_request=False,
        )

    @staticmethod
    def _chunk_block_ranges(
        start_block: int, end_block: int, total_blocks: int, num_remote_blocks: int
    ) -> tuple[slice, slice] | None:
        """Map a full-attention group's blocks `[start_block, end_block)` of
        `total_blocks` onto D's uncached suffix: slices of the job's ids and
        of D's ids for the group."""
        remote_start = total_blocks - num_remote_blocks
        start = max(start_block, remote_start)
        if start >= end_block:
            return None
        return (
            slice(start - start_block, end_block - start_block),
            slice(start - remote_start, end_block - remote_start),
        )

    def _finish_chunk_job(self, task: _ChunkTask, failed: bool = False) -> None:
        task.state.pending_jobs -= 1
        task.state.failed |= failed

    def _set_chunk_finished(self, req_id: ReqId, block_ids: BlockIds) -> bool:
        """Record that a request with chunk jobs finished; its hand-off then
        waits for those jobs. False if the request has no chunk jobs."""
        state = self._chunk_states.get(req_id)
        if state is None:
            return False
        state.finished_blocks = block_ids
        return True

    def _process_chunk_handoffs(self) -> None:
        """Hand finished requests off to D once their chunk WRITEs are done."""
        finished = [
            (req_id, state)
            for req_id, state in self._chunk_states.items()
            if state.finished_blocks is not None
        ]
        for req_id, state in finished:
            if state.reg_data is None:
                state.reg_data = self._pop_matching_registration(req_id)
            if state.reg_data is not None and state.pending_jobs > 0:
                continue
            self._drop_chunk_request(req_id)
            assert state.finished_blocks is not None
            if state.notified and not state.failed:
                # The last chunk's WRITE carried the completion notification:
                # report the request like a whole-request push whose WRITEs
                # completed.
                with self._sending_transfers_lock:
                    self._sending_transfers[req_id] = []
                    if state.reg_data is not None:
                        self._inflight_pushes[req_id] = state.reg_data[
                            "decode_engine_id"
                        ]
            elif state.reg_data is None:
                # D has not registered yet: push the whole request on arrival.
                self._push_finished_blocks[req_id] = state.finished_blocks
            else:
                # A chunk was not written. A failed notifying WRITE sent no
                # notification, so pushing the whole request is safe.
                self._do_start_push_kv(req_id, state.finished_blocks, state.reg_data)

    # --- D-side registration send (writer thread) ---------------------- #

    def _send_registration_to_p(
        self,
        req_id: str,
        reg_data: dict[str, Any],
    ) -> None:
        """Handshake (if needed) then send PUSH_REG. `send_notif` always
        executes on the writer; the handshake runs on the background executor
        and the request is re-queued onto `_reg_send_inbox` once it
        completes (at which point `_ensure_handshake` returns `None` and we
        send directly)."""
        remote_pp_size = reg_data.get("remote_pp_size", 1)
        fut = self._ensure_handshake(
            reg_data["remote_engine_id"],
            reg_data["remote_host"],
            reg_data["remote_port"],
            reg_data["remote_tp_size"],
            pp_size=remote_pp_size,
            # D only ever sends PUSH_REG notifs to P and never reads or writes
            # P's memory in push mode, so it never needs the transfer
            # descriptors set up by the full add_remote_agent path.
            notif_agents_only=True,
        )
        if fut is None:
            self._do_send_reg_notif(req_id, reg_data)
            return

        def _on_handshake(
            f: Future[tuple[dict[tuple[int, int], str], float]],
            rid: str = req_id,
            rd: dict[str, Any] = reg_data,
        ) -> None:
            try:
                f.result()
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_handshake_failed", req_id=rid, error=e
                )
                self._failed_recv_reqs.put(rid)
                return
            # Re-queue for the writer to send now that the handshake is done.
            self._reg_send_inbox.put((rid, rd))
            # Wake the writer so it sends the PUSH_REG promptly even if
            # otherwise parked.
            self._push_writer_wake.set()

        fut.add_done_callback(_on_handshake)

    def _do_send_reg_notif(self, req_id: str, reg_data: dict[str, Any]) -> None:
        engine_id = reg_data["remote_engine_id"]
        notif_msg = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg_data)
        # _remote_agents is mutated on other threads; snapshot under the lock.
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        if not agents:
            logger.error(
                "No remote agents for engine %s; cannot send registration for %s",
                engine_id,
                req_id,
            )
            self.xfer_stats.record_failed_notification()
            self._failed_recv_reqs.put(req_id)
            return
        for rank, agent_name in agents.items():
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_notif_failed",
                    req_id=req_id,
                    error=e,
                    remote_rank=rank,
                )
                self.xfer_stats.record_failed_notification()
                # Earlier registrations may still trigger WRITEs into D's blocks.
                # Keep the receive pending until those writes are finished.
        logger.debug(
            "Sent PUSH_REG for %s to engine %s (%dB)", req_id, engine_id, len(notif_msg)
        )

    # --- Matching helpers --------------------------------------------- #

    def _pop_matching_registration(self, request_id: str) -> dict[str, Any] | None:
        """Pop the D-side registration matching *request_id*.

        Exact key first, then a match after stripping the random suffix from
        both sides. No match leaves the request unmatched (push not started).
        """
        data = self._pending_d_registrations.pop(request_id, None)
        if data is not None:
            return data
        base_id = get_base_request_id(request_id)
        for reg_id in list(self._pending_d_registrations):
            if get_base_request_id(reg_id) == base_id:
                return self._pending_d_registrations.pop(reg_id)
        return None

    def _pop_matching_finished_blocks(
        self, request_id: str
    ) -> tuple[str, BlockIds] | None:
        """Pop the P-side finished blocks matching *request_id*.

        Same lookup as `_pop_matching_registration`: exact key, then a
        match after stripping the random suffix from both sides.
        """
        blocks = self._push_finished_blocks.pop(request_id, None)
        if blocks is not None:
            return request_id, blocks
        base_id = get_base_request_id(request_id)
        for fin_id in list(self._push_finished_blocks):
            if get_base_request_id(fin_id) == base_id:
                return fin_id, self._push_finished_blocks.pop(fin_id)
        return None

    # --- WRITE transfer logic (writer thread) ------------------------- #

    def _reap_expired_send_leases(self, done_sending: set[str]) -> None:
        with self._sending_transfers_lock:
            super()._reap_expired_send_leases(done_sending)
        now = time.perf_counter()
        if now < self._next_held_lease_check:
            return
        self._next_held_lease_check = now + _HELD_LEASE_WARNING_INTERVAL_S
        # Expired leases left after reaping are held for in-flight WRITEs.
        held = [(t, r) for r, t in self._reqs_to_send.items() if now >= t]
        if held:
            expires, req_id = min(held)
            logger.warning(
                "%d expired KV lease(s) held until their in-flight WRITEs end; "
                "the oldest, request %s, expired %.0fs ago.",
                len(held),
                req_id,
                now - expires,
            )

    def _has_inflight_send(self, req_id: str) -> bool:
        # Called by the reaper above, under `_sending_transfers_lock`.
        return req_id in self._inflight_pushes or any(
            rid == req_id for rid, _ in self._inflight_chunk_transfers.values()
        )

    def _evict_stale_engines(self) -> None:
        # The writer and engine threads both start handshakes. The lock
        # serializes their evictions and keeps a push from starting meanwhile.
        with self._sending_transfers_lock:
            super()._evict_stale_engines()

    def _engines_with_inflight_transfers(self) -> set[EngineId]:
        # Called by the eviction above, under `_sending_transfers_lock`.
        busy = super()._engines_with_inflight_transfers()
        return (
            busy
            | set(self._inflight_pushes.values())
            | {eid for _, eid in self._inflight_chunk_transfers.values()}
        )

    def _do_start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        with self._sending_transfers_lock:
            # Released requests have left both; their blocks may be reused.
            if (
                request_id not in self._reqs_to_send
                and request_id not in self._reqs_to_process
            ):
                logger.warning("Not pushing KV for %s: already released.", request_id)
                return
            self._inflight_pushes[request_id] = registration_data["decode_engine_id"]
        try:
            self._start_push_kv(request_id, local_block_ids, registration_data)
        finally:
            with self._sending_transfers_lock:
                if not self._sending_transfers.get(request_id):
                    self._inflight_pushes.pop(request_id, None)

    def _start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        """Start push-based KV transfer from P worker to D node.

        The P→D handshake runs on the base worker's background executor.
        If it isn't ready yet we register a completion callback, defer the
        WRITE, and re-drive this request via `_deferred_push_inbox` once
        the handshake resolves -- so the writer thread never blocks on the
        network (mirrors `_send_registration_to_p`).
        """
        if not local_block_ids:
            logger.warning("No local blocks to push for request %s", request_id)
            return

        # `local_block_ids` are P's logical block IDs; `remote_block_ids`
        # (D's, from the PUSH_REG notif) are also logical.
        decode_engine_id = registration_data["decode_engine_id"]
        remote_block_ids = registration_data["local_block_ids"]
        decode_request_id = registration_data["request_id"]

        # Runs on the background executor; defer the WRITE until it's ready.
        fut = self._ensure_handshake(
            decode_engine_id,
            registration_data["decode_host"],
            registration_data["decode_port"],
            registration_data["decode_tp_size"],
        )
        if fut is not None:

            def _on_handshake(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                rid: str = request_id,
                blocks: BlockIds = local_block_ids,
                rd: dict[str, Any] = registration_data,
            ) -> None:
                if (e := f.exception()) is not None:
                    # The engine reclaims the blocks via the TTL so we dont free here
                    self._log_failure(
                        failure_type="push_handshake_failed", req_id=rid, error=e
                    )
                    return
                self._deferred_push_inbox.put((rid, blocks, rd))
                self._push_writer_wake.set()

            fut.add_done_callback(_on_handshake)
            return
        # Keep the engine alive while it is actively receiving pushes, mirroring
        # how pull-mode transfers touch _engine_last_active in start_load_kv.
        self._engine_last_active[decode_engine_id] = time.perf_counter()

        logical_local = self._as_grouped_block_ids(local_block_ids)
        logical_remote = self._as_grouped_block_ids(remote_block_ids)
        physical_local = self._logical_to_kernel_block_ids(
            logical_local, self._physical_blocks_per_logical_kv_block
        )

        push_meta = ReqMeta(
            local_block_ids=logical_local,
            local_physical_block_ids=physical_local,
            tp_size=self.world_size,
            remote=RemoteMeta(
                block_ids=logical_remote,
                host="",
                port=0,
                engine_id=decode_engine_id,
                request_id=decode_request_id,
            ),
        )

        t0 = time.perf_counter()
        self._xfer_blocks_for_req(req_id=request_id, meta=push_meta)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > 200.0:
            logger.warning(
                "_do_start_push_kv for %s took %.1fms (slow NIXL submission)",
                request_id,
                elapsed_ms,
            )

    @staticmethod
    def _as_grouped_block_ids(block_ids: BlockIds) -> BlockIds:
        """Normalise a sequence of block IDs to a tuple-of-groups shape.

        `BlockIds` is canonically a tuple of per-group lists, but some
        registration payloads collapse a single-group case to a flat
        list. Re-wrap that case so downstream group-aware helpers see a
        consistent shape."""
        if block_ids and not isinstance(block_ids[0], (list, tuple)):
            return (list(block_ids),)
        return block_ids

    def _xfer_blocks_for_req(
        self,
        req_id: str,
        meta: ReqMeta,
        *,
        notif_msg: bytes | None = None,
        track_request: bool = True,
    ) -> list[TransferHandle]:
        """Issue WRITE transfers to one or more remote TP ranks."""
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        # Expand D's logical IDs using the ratio learned during the
        # NIXL handshake. `meta` is freshly built by
        # `_do_start_push_kv` so mutating it here is safe.
        meta.remote.block_ids = self._logical_to_kernel_block_ids(
            meta.remote.block_ids,
            remote_info.remote_physical_blocks_per_logical,
        )
        remote_block_ids = meta.remote.block_ids
        local_block_ids = meta.local_physical_block_ids
        if not self._single_remote_stage(engine_id).pairs.groups_match:
            raise NotImplementedError(
                "NixlPushConnector does not support different producer and "
                "consumer cache-group layouts"
            )

        # MLA latent is replicated across D's TP ranks: the tp-mapping
        # collapses it to one rank (fine for reads), but push must WRITE every
        # D rank or the rest decode stale KV. For hybrid MLA+SSM the sharded
        # SSM state already targets every covered D rank, so only the
        # attention groups need widening; pure MLA writes to all handshaked
        # ranks (only the dst differs per rank).
        replicate_attn = self.use_mla and tp_ratio < 0
        if replicate_attn and not self._has_mamba:
            assert len(plan.all_source_ranks) == 1
            write_ranks = sorted(self._single_remote_stage(engine_id).xfer_side_handles)
        else:
            write_ranks = list(plan.all_source_ranks)

        num_groups = len(local_block_ids)

        def group_ids(block_ids: BlockIds, rank: int) -> BlockIds:
            return [
                list(block_ids[g])
                if (self._is_csa_linear and tp_ratio < 0)
                or (replicate_attn and _is_attention_spec(self._group_spec_types[g]))
                or rank in plan.source_ranks_per_group[g]
                else []
                for g in range(num_groups)
            ]

        read_specs = [
            ReadSpec(
                remote_rank=rank,
                local_block_ids=group_ids(local_block_ids, rank),
                remote_block_ids=group_ids(remote_block_ids, rank),
            )
            for rank in write_ranks
        ]

        handles: list[int] = []
        for i, spec in enumerate(read_specs):
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _xfer_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            if tp_ratio < 0 and (not self.use_mla or len(plan.all_source_ranks) > 1):
                # Multiple targets: write each rank its chunk of local memory.
                # Hybrid MLA+SSM also lands here: its split handles replicate
                # the attention descriptors and chunk only the SSM state.
                split_key = (tp_ratio, remote_block_size)
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[split_key][i]
            else:
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]

            remote_xfer_side_handle = self._single_remote_stage(
                meta.remote.engine_id
            ).xfer_side_handles[spec.remote_rank]

            handle = self._xfer_blocks(
                read_spec=spec,
                request_id=req_id,
                dst_engine_id=meta.remote.engine_id,
                remote_request_id=meta.remote.request_id,
                local_xfer_side_handle=local_xfer_side_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
                notif_msg=notif_msg,
            )
            if handle is not None:
                handles.append(handle)

        # Publish all the request's WRITE handles in one locked update: a
        # partial set would let `_pop_done_transfers` finish the request
        # early, then double-report it as the remaining writes land.
        if handles and track_request:
            with self._sending_transfers_lock:
                self._sending_transfers[req_id].extend(handles)
        return handles

    def _xfer_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
        notif_msg: bytes | None = None,
    ) -> int | None:
        """Post a WRITE point-to-point xfer request.

        Returns the in-flight transfer handle (so the caller can track all of
        a request's handles atomically), or `None` if nothing was submitted.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)

        if notif_msg is None:
            notif_msg = f"{remote_request_id}:{self.world_size}".encode()

        if len(local_block_ids) == 0:
            logger.warning("No blocks to push for request %s", request_id)
            return None

        # Prefix caching: D allocated only uncached blocks, so on a partial hit it
        # sends fewer than P's. End-trim P's blocks to that same suffix so we WRITE only
        # the uncomputed tail into D's slots. Runs on kernel ids, post-expansion.
        remote_block_ids, local_block_ids = self._apply_prefix_caching(
            decode_block_ids=remote_block_ids,
            prefill_block_ids=local_block_ids,
            decode_physical_per_logical=remote_info.remote_physical_blocks_per_logical,
            prefill_physical_per_logical=self._physical_blocks_per_logical_kv_block,
        )

        local_block_ids = list(local_block_ids)
        remote_block_ids = list(remote_block_ids)
        assert len(local_block_ids) == len(remote_block_ids), (
            f"push group-count mismatch for {request_id}: {len(local_block_ids)} "
            f"local vs {len(remote_block_ids)} remote groups"
        )
        for i in range(len(local_block_ids)):
            assert len(local_block_ids[i]) == len(remote_block_ids[i]), (
                f"push block-count mismatch for {request_id} group {i}: "
                f"{len(local_block_ids[i])} local vs "
                f"{len(remote_block_ids[i])} remote blocks"
            )

        # Get descs ids. Pair k writes local region pairs.local[k] into remote
        # region pairs.remote[k] at its cache group's blocks.
        stage = self._single_remote_stage(dst_engine_id)
        pairs = stage.pairs
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
            region_num_blocks=stage.region_num_blocks,
            pairs=(pairs.remote, pairs.group),
            ssm_regions=pairs.remote_ssm_regions,
            ssm_num_blocks=stage.ssm_num_blocks,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_num_blocks=self.region_num_blocks,
            pairs=(pairs.local, pairs.group),
            ssm_num_blocks=(
                self._ssm_num_blocks if self._has_decoupled_ssm_pool else None
            ),
            ssm_only_regions=self._decoupled_ssm_only_regions or None,
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        handle = None
        try:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "WRITE",
                local_xfer_side_handle,
                local_block_descs_ids,
                remote_xfer_side_handle,
                remote_block_descs_ids,
                notif_msg=notif_msg,
            )
            self.nixl_wrapper.transfer(handle)
            # Caller tracks the handle (atomically with the request's other
            # writes) so P can free blocks once all of them are done.
            return handle
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Push WRITE submission failed; releasing handle",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            # On the P side this WRITE failure is purely outbound; we
            # don't have a `_recving_metadata` entry to invalidate, so
            # we just release the handle and let the engine reschedule
            # via the lease / watchdog.
            with self._sending_transfers_lock:
                self._send_failures.add(request_id)
            if not self._handle_failed_transfer(request_id, handle):
                return handle
            return None

    # --- Notification handling on engine main thread ------------------ #

    def _get_new_notifs(self) -> set[str]:
        """Drain HB / completion notifs forwarded by the writer thread.

        The writer owns `nixl_wrapper.get_new_notifs` for push; PUSH_REG
        notifs are handled there. P learns of finished pushes from its WRITE
        handles, so this never reports finished sends.
        """
        while True:
            try:
                notif = self._pending_completion_notifs.get_nowait()
            except queue.Empty:
                break

            msg = notif.decode("utf-8")
            if msg.startswith(HB_NOTIF_PREFIX):
                self._handle_heartbeat(msg[len(HB_NOTIF_PREFIX) :])
                continue

            req_id, tp_size = msg.rsplit(":", 1)

            if (meta := self._recving_metadata.get(req_id)) is None:
                # The lease may have expired before the notif arrived.
                self.xfer_stats.record_notification_after_expiry()
                logger.error(
                    "Unrecognized request %s notif (may have expired).", req_id
                )
                continue
            # Consumer waits for one notif per producer rank writing
            # here: pp_size stages * producers-per-consumer (>1 when
            # producer TP > consumer TP; tp_size is the producer TP).
            producers_per_consumer = max(1, int(tp_size) // self.world_size)
            pp_size = meta.pp_size
            if meta.remote is not None:
                pp_size = max(
                    pp_size, self._remote_pp_sizes.get(meta.remote.engine_id, 1)
                )
            expected_notifs = pp_size * producers_per_consumer
            self.consumer_notification_counts_by_req[req_id] += 1
            if self.consumer_notification_counts_by_req[req_id] < expected_notifs:
                continue
            del self.consumer_notification_counts_by_req[req_id]
            # P drove the transfer (we own no NIXL handle), so
            # materialise an empty `_recving_transfers` entry for
            # `_pop_done_transfers` to report done.
            self._recving_transfers.setdefault(req_id, [])
        return set()

    def _poll_chunk_transfers(self) -> None:
        done: set[str] = set()
        failed: set[str] = set()
        telemetries: list[Any] = []
        failed_transfers = 0

        self._chunk_failed_handles.intersection_update(
            h for hs in self._chunk_transfers.values() for h in hs
        )
        for transfer_id, handles in list(self._chunk_transfers.items()):
            in_progress: list[TransferHandle] = []
            for handle in handles:
                if handle in self._chunk_failed_handles:
                    if self._try_release_xfer_handle(transfer_id, handle):
                        self._chunk_failed_handles.discard(handle)
                    else:
                        in_progress.append(handle)
                    continue
                try:
                    xfer_state = self.nixl_wrapper.check_xfer_state(handle)
                    if xfer_state == "DONE":
                        telemetries.append(self.nixl_wrapper.get_xfer_telemetry(handle))
                        self.nixl_wrapper.release_xfer_handle(handle)
                    elif xfer_state == "PROC":
                        in_progress.append(handle)
                    else:
                        self._log_failure(
                            failure_type="transfer_failed",
                            req_id=transfer_id,
                            xfer_state=xfer_state,
                        )
                        failed_transfers += 1
                        failed.add(transfer_id)
                        if not self._try_release_xfer_handle(transfer_id, handle):
                            self._chunk_failed_handles.add(handle)
                            in_progress.append(handle)
                except Exception as e:
                    self._log_failure(
                        failure_type="transfer_exception",
                        req_id=transfer_id,
                        error=e,
                    )
                    failed_transfers += 1
                    failed.add(transfer_id)
                    if not self._try_release_xfer_handle(transfer_id, handle):
                        self._chunk_failed_handles.add(handle)
                        in_progress.append(handle)

            if not in_progress:
                done.add(transfer_id)
                del self._chunk_transfers[transfer_id]
            else:
                self._chunk_transfers[transfer_id] = in_progress

        if telemetries or failed_transfers:
            self._completed_push_inbox.put(
                (set(), set(), telemetries, failed_transfers)
            )
        # A failed WRITE may still have sibling handles in flight.
        for transfer_id in failed:
            self._chunk_transfer_tasks[transfer_id].state.failed = True
        if done:
            with self._sending_transfers_lock:
                for transfer_id in done:
                    self._inflight_chunk_transfers.pop(transfer_id, None)
        for transfer_id in done:
            self._finish_chunk_job(self._chunk_transfer_tasks.pop(transfer_id))
        for retirement in list(self._chunk_retirements):
            retired = retirement.preempted | retirement.aborted
            if any(
                task.job.request_id in retired
                for task in self._chunk_transfer_tasks.values()
            ):
                continue
            for req_id in retirement.preempted:
                state = self._chunk_states.get(req_id)
                # A notifying WRITE that failed did not hand the request off.
                if state is not None and state.notified and state.failed:
                    self._restart_chunk_request(req_id)
            self._chunk_retirements.remove(retirement)
            retirement.done.set()

    def get_transfer_results(self) -> KVConnectorTransferResults:
        # Engine main thread asking for completions: also wake the writer
        # so it gets a chance to drain NIXL notifs (heartbeats, completion
        # notifs, late PUSH_REGs) even if it had been parked.
        self._push_writer_wake.set()

        results = super().get_transfer_results()
        self._has_active_recvs = bool(self._recving_metadata)
        done_sending = results.finished_sending

        # `_pop_done_transfers` and the writer's `_poll_sending_transfers_on_writer`
        # both consume `_sending_transfers` under `_sending_transfers_lock`.
        # Draining `_completed_push_inbox` under the same lock keeps completion
        # accounting atomic with `_inflight_pushes` and `_sending_transfers`.
        telemetries: list[Any] = []
        failed_transfers = 0
        with self._sending_transfers_lock:
            done_pushing: set[ReqId] = set()
            failed_pushing: set[ReqId] = set()
            while True:
                try:
                    done_batch, failed_batch, t_batch, f_count = (
                        self._completed_push_inbox.get_nowait()
                    )
                except queue.Empty:
                    break
                done_pushing.update(done_batch)
                failed_pushing.update(failed_batch)
                telemetries.extend(t_batch)
                failed_transfers += f_count

            popped_done, popped_failed = self._pop_done_transfers(
                self._sending_transfers
            )
            done_pushing.update(popped_done)
            failed_pushing.update(popped_failed)
            for req_id in done_pushing:
                self._inflight_pushes.pop(req_id, None)
            # Remember failures until the final sibling WRITE completes.
            self._send_failures.update(failed_pushing)
            successful = {
                req_id
                for req_id in done_pushing - self._send_failures
                if req_id in self._reqs_to_send or req_id in self._reqs_to_process
            }
            self._send_failures.difference_update(done_pushing | done_sending)
        for telemetry in telemetries:
            self.xfer_stats.record_transfer(telemetry)
        for _ in range(failed_transfers):
            self.xfer_stats.record_failed_transfer()
        # Expired requests were already reported, even if their WRITEs finish later.
        done_pushing = successful
        for req_id in done_pushing:
            self._reqs_to_send.pop(req_id, None)
            self._reqs_to_process.discard(req_id)
            done_sending.add(req_id)

        # Tell the writer to drop any state it still holds for any
        # request that just finished (push completed) or expired
        # (lease ran out without a D registration ever arriving).
        for req_id in done_sending:
            self._evict_finished_inbox.put(req_id)
        if done_sending:
            self._push_writer_wake.set()

        return results
