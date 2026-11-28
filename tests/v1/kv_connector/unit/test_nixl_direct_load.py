# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Held P notifications and whole-request pulls of Mooncake direct-decode split
loads in the NIXL pull worker."""

import pytest

from tests.v1.kv_connector.unit.test_nixl_connector import recv_worker  # noqa: F401
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    RemoteMeta,
    ReqMeta,
)

pytestmark = pytest.mark.cpu_test


def _split_meta() -> ReqMeta:
    return ReqMeta(
        local_block_ids=([7, 8],),
        local_physical_block_ids=([7, 8],),
        tp_size=1,
        remote=RemoteMeta(
            block_ids=([1, 2, 3, 4],),
            host="prefill",
            port=1,
            engine_id="engine",
            request_id="remote-req",
        ),
        awaiting_kvs=True,
        local_num_computed_blocks=(6,),
        fallback_local_block_ids=([5, 6, 7, 8],),
        fallback_local_num_computed_blocks=(4,),
    )


@pytest.fixture
def held_worker(recv_worker):  # noqa: F811
    """A split load whose NIXL part has one READ in flight, P's notification held."""
    worker = recv_worker
    meta = _split_meta()
    worker._recving_metadata = {"req": meta}
    worker._direct_loads.arm("req", meta)
    worker._pending_recv_notifs = {"req": [("prefill", b"remote-req:1")]}
    worker._recving_transfers["req"] = [101]
    worker.nixl_wrapper.check_xfer_state.return_value = "DONE"
    worker.fallback_reads = []

    def read_blocks_for_req(req_id, meta):
        worker.fallback_reads.append(meta)
        worker._recving_transfers[req_id].append(102)

    worker._read_blocks_for_req = read_blocks_for_req
    return worker


def test_mooncake_success_releases_the_held_notification(held_worker):
    worker = held_worker
    assert "req" in worker.get_transfer_results().finished_recving
    worker.nixl_wrapper.send_notif.assert_not_called()

    assert worker.resolve_direct_load("req", ok=True) is False
    worker.nixl_wrapper.send_notif.assert_called_once_with(
        "prefill", notif_msg=b"remote-req:1"
    )
    assert worker.fallback_reads == []


def test_mooncake_failure_pulls_the_whole_request(held_worker):
    worker = held_worker
    assert "req" in worker.get_transfer_results().finished_recving

    assert worker.resolve_direct_load("req", ok=False) is True
    (fallback,) = worker.fallback_reads
    assert fallback.local_block_ids == ([5, 6, 7, 8],)
    assert fallback.local_num_computed_blocks == (4,)
    assert fallback.remote.block_ids == ([1, 2, 3, 4],)
    # The whole-request pull carries P's notification instead.
    assert "req" not in worker._pending_recv_notifs
    worker.nixl_wrapper.send_notif.assert_not_called()

    results = worker.get_transfer_results()
    assert "req" not in results.finished_recving
    fallbacks = worker.pop_direct_load_fallbacks()
    assert fallbacks.finished_recving == {"req"}
    assert fallbacks.failed_recving == set()


def test_failure_seen_first_pulls_once_the_nixl_part_lands(held_worker):
    worker = held_worker
    assert worker.resolve_direct_load("req", ok=False) is True
    assert worker.fallback_reads == []

    assert "req" in worker.get_transfer_results().finished_recving
    assert len(worker.fallback_reads) == 1
    assert worker.pop_direct_load_fallbacks().finished_recving == set()

    worker.get_transfer_results()
    assert worker.pop_direct_load_fallbacks().finished_recving == {"req"}


def test_nixl_part_failure_fails_the_promised_pull(held_worker):
    worker = held_worker
    assert worker.resolve_direct_load("req", ok=False) is True
    worker.nixl_wrapper.check_xfer_state.return_value = "ERR"

    assert "req" in worker.get_transfer_results().failed_recving
    fallbacks = worker.pop_direct_load_fallbacks()
    assert fallbacks.finished_recving == fallbacks.failed_recving == {"req"}
    assert worker.fallback_reads == []
    worker.nixl_wrapper.send_notif.assert_not_called()


def test_fallback_keeps_the_remote_block_ids(recv_worker):  # noqa: F811
    meta = _split_meta()
    recv_worker._direct_loads.arm("req", meta)
    assert meta.remote is not None
    meta.remote.block_ids[0][:] = [9, 9, 9, 9]
    recv_worker._recving_metadata = {}
    recv_worker._direct_loads.resolve("req", ok=False)
    _, fallback = recv_worker._direct_loads.on_nixl_done("req")
    assert fallback is not None and fallback.remote.block_ids == ([1, 2, 3, 4],)
