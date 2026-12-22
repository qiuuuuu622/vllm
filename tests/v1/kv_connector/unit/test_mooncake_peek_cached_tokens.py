# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MooncakeStoreConnector side-effect-free peek_num_cached_tokens."""

from __future__ import annotations

from concurrent.futures import Future
import time
from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    LoadSpec,
    MooncakeLookupResult,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
    MooncakeStoreScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    LookupKeyClient,
    LookupState,
    _lookup_signature,
)


def _make_client() -> LookupKeyClient:
    client = object.__new__(LookupKeyClient)
    client._closed = False
    client._lookups = {}
    client._lookup_ttl_s = 30.0
    return client


def test_lookup_key_client_peek_hit_length_is_side_effect_free() -> None:
    client = _make_client()
    hashes = [b"h0", b"h1", b"h2"]

    # Pending future -> 0 without blocking or mutating _lookups.
    fut_pending: Future[MooncakeLookupResult] = Future()
    client._lookups["req_pending"] = LookupState(
        future=fut_pending,
        signature=_lookup_signature(6912, hashes),
        deadline=time.monotonic() + 5.0,
        start_tokens=0,
        request_id=1,
    )
    assert client.peek_hit_length("req_pending", 6912, hashes, 0) == 0
    assert "req_pending" in client._lookups

    # Completed prefetch future -> returns hit_length without consuming _lookups.
    fut_done: Future[MooncakeLookupResult] = Future()
    fut_done.set_result(MooncakeLookupResult(4608))
    client._lookups["req_done"] = LookupState(
        future=fut_done,
        signature=_lookup_signature(6912, hashes),
        deadline=time.monotonic() + 5.0,
        start_tokens=0,
        request_id=2,
    )
    assert client.peek_hit_length("req_done", 6912, hashes, 0) == 4608
    assert client.peek_hit_length("req_done", 6912, hashes, 2304) == 4608
    assert "req_done" in client._lookups

    # Earlier start_tokens required than what was queried -> 0.
    client._lookups["req_done"].start_tokens = 2304
    assert client.peek_hit_length("req_done", 6912, hashes, 0) == 0


def test_mooncake_scheduler_and_connector_peek_num_cached_tokens() -> None:
    client = _make_client()
    hashes = [b"b" * 32 for _ in range(30)]
    fut: Future[MooncakeLookupResult] = Future()
    fut.set_result(MooncakeLookupResult(66816))
    client._lookups["req_64k"] = LookupState(
        future=fut,
        signature=_lookup_signature(67433, hashes),
        deadline=time.monotonic() + 5.0,
        start_tokens=0,
        request_id=7,
    )

    sched = object.__new__(MooncakeStoreScheduler)
    sched.enable_lookup = True
    sched._load_failed_req_ids = set()
    sched.enable_partial_hash_hits = False
    sched._block_size = 2304
    sched._hash_block_size = 64
    sched.kv_role = "kv_producer"
    sched._store_coord = None
    sched.load_specs = {}
    sched.client = client

    req = SimpleNamespace(
        request_id="req_64k",
        num_tokens=67433,
        block_hashes=hashes,
        skip_reading_external_kv=False,
        local_prefix_tail_tokens=0,
    )

    conn = object.__new__(MooncakeStoreConnector)
    conn.connector_scheduler = sched

    # Prefetch hit visible without mutating load_specs or consuming lookup.
    assert conn.peek_num_cached_tokens(req, 0) == 66816
    assert conn.peek_num_cached_tokens(req, 2304) == 66816 - 2304
    assert sched.load_specs == {}
    assert "req_64k" in client._lookups

    # Existing LoadSpec takes precedence cleanly.
    sched.load_specs["req_64k"] = LoadSpec(
        vllm_cached_tokens=0,
        kvpool_cached_tokens=64512,
        can_load=False,
    )
    assert conn.peek_num_cached_tokens(req, 2304) == 64512 - 2304
