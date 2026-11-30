# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wire-format constants for the LookupKey ZMQ admin channel.

This is the single source of truth shared by `LookupKeyClient` and
`LookupKeyServer` on the scheduler<->worker rank-0 admin channel.

Wire format (DEALER/ROUTER over IPC). The client may have many requests in
flight; the server answers them out of order and the request id pairs each
reply with its request.

    Request: [request_id] [budget_ms] [msg_type: bytes] [payload_frames...]
      request_id: u64 big-endian, 8 bytes; echoed back in the reply
      budget_ms: u32 big-endian, 4 bytes; time the client will wait. The
                 server skips a request still queued once its budget is spent.

    Reply: [request_id] [status] [payload]
      status: RESP_OK, RESP_ERR (the handler failed) or RESP_EXPIRED (the
              budget ran out before the handler started)

      msg_type == LOOKUP_MSG:
          frame 1: num_tokens (u32 big-endian, 4 bytes); the worker derives
                   the aligned lookup length
          frame 2: hash_len (u16 big-endian, 2 bytes) — byte length of each
                   fixed-size block hash (0 when there are no hashes)
          frame 3: raw block hashes concatenated back-to-back (each hash_len
                   bytes); the server splits on hash_len
          frame 4: start_tokens (u32 big-endian, 4 bytes); prefix tokens HBM
                   holds, so the Store is checked only past them
        Reply payload (RESP_OK): hit_length (u32 big-endian, first 4 bytes),
                  shared_prefix_boundary (u32, next 4 bytes), followed by zero
                  or more 8-byte tail-key boundaries. Each entry is group_id
                  (u32), then boundary_tokens (u32).

      msg_type == RESET_MSG:
          (no payload frames)
        Reply payload: empty; status RESP_OK or RESP_ERR

The first frame of every request is a named bytes tag (not a numeric
sentinel that aliases the data field) so the protocol stays
self-describing and extensible: adding new admin commands requires
only a new tag and a new dispatch branch.

Mirrors the named-tag convention used by the NIXL connector (see
`vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py`).
"""

import json
import struct
from collections.abc import Sequence

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BlobBlockHashes,
    MooncakeLookupResult,
    TailKeyBoundary,
)
from vllm.v1.core.kv_cache_utils import BlockHash

# Request message-type tags. Frame 0 of every request.
LOOKUP_MSG: bytes = b"lookup"
RESET_MSG: bytes = b"reset"
PROBE_DIRECT_MSG: bytes = b"probe_direct"

# Single-byte reply status codes.
RESP_OK: bytes = b"\x01"
RESP_ERR: bytes = b"\x00"
RESP_EXPIRED: bytes = b"\x02"

REQUEST_ID_SIZE: int = 8
BUDGET_MS_SIZE: int = 4

# group_id (u32), boundary_tokens (u32).
TAIL_KEY_BOUNDARY_ENTRY_SIZE: int = 8
# start, target, hash_block_size, align (u32 each), hash_len (u16), memory_only (u8).
_PROBE_HEADER_STRUCT = struct.Struct("!IIIIHB")


def encode_lookup_response(result: MooncakeLookupResult) -> bytes:
    payload = bytearray(result.hit_length.to_bytes(4, "big"))
    payload.extend(result.shared_prefix_boundary.to_bytes(4, "big"))
    for boundary in result.tail_key_boundaries:
        payload.extend(boundary.group_id.to_bytes(4, "big"))
        payload.extend(boundary.num_tokens.to_bytes(4, "big"))
    return bytes(payload)


def decode_lookup_response(payload: bytes) -> MooncakeLookupResult:
    if len(payload) < 8 or (len(payload) - 8) % TAIL_KEY_BOUNDARY_ENTRY_SIZE:
        raise ValueError("Invalid Mooncake lookup response")

    hit_length = int.from_bytes(payload[:4], "big")
    shared_prefix_boundary = int.from_bytes(payload[4:8], "big")
    boundaries = tuple(
        TailKeyBoundary(
            group_id=int.from_bytes(payload[offset : offset + 4], "big"),
            num_tokens=int.from_bytes(payload[offset + 4 : offset + 8], "big"),
        )
        for offset in range(8, len(payload), TAIL_KEY_BOUNDARY_ENTRY_SIZE)
    )
    return MooncakeLookupResult(hit_length, boundaries, shared_prefix_boundary)


def encode_probe_direct_request(
    start_tokens: int,
    target_tokens: int,
    hash_block_size: int,
    align_tokens: int,
    probe_groups: Sequence[tuple[int, Sequence[str]]],
    block_hashes: Sequence[BlockHash],
    memory_only: bool = False,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Encode a `PROBE_DIRECT_MSG` request into ZMQ payload frames."""
    needed_hashes = target_tokens // hash_block_size
    used_hashes = block_hashes[:needed_hashes]
    hash_len = len(used_hashes[0]) if used_hashes else 0
    header = _PROBE_HEADER_STRUCT.pack(
        start_tokens,
        target_tokens,
        hash_block_size,
        align_tokens,
        hash_len,
        int(memory_only),
    )
    groups_json = json.dumps(
        [[chunk_size, list(prefixes)] for chunk_size, prefixes in probe_groups],
        separators=(",", ":"),
    ).encode("utf-8")
    return PROBE_DIRECT_MSG, header, groups_json, b"".join(used_hashes)


def decode_probe_direct_request(
    header_bytes: bytes,
    groups_bytes: bytes,
    hashes_buffer: memoryview,
) -> tuple[
    int,
    int,
    int,
    int,
    tuple[tuple[int, tuple[str, ...]], ...],
    BlobBlockHashes,
    bool,
]:
    """Decode `PROBE_DIRECT_MSG` payload frames on `LookupKeyServer`."""
    if len(header_bytes) != _PROBE_HEADER_STRUCT.size:
        raise ValueError("Invalid Mooncake direct-probe header")
    (
        start_tokens,
        target_tokens,
        hash_block_size,
        align_tokens,
        hash_len,
        memory_only,
    ) = _PROBE_HEADER_STRUCT.unpack(header_bytes)
    raw_groups = json.loads(groups_bytes.decode("utf-8"))
    probe_groups = tuple(
        (int(chunk_size), tuple(str(p) for p in prefixes))
        for chunk_size, prefixes in raw_groups
    )
    return (
        start_tokens,
        target_tokens,
        hash_block_size,
        align_tokens,
        probe_groups,
        BlobBlockHashes(hashes_buffer, hash_len),
        bool(memory_only),
    )


def encode_probe_direct_response(verified_end_tokens: int) -> bytes:
    return verified_end_tokens.to_bytes(4, "big")


def decode_probe_direct_response(payload: bytes) -> int:
    if len(payload) != 4:
        raise ValueError("Invalid Mooncake direct-probe response")
    return int.from_bytes(payload, "big")
