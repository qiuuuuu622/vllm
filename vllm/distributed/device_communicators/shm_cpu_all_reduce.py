# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lock-free POSIX shared-memory all-reduce for small CPU tensors within one node.

Even with P2P recursive doubling, Gloo executes CPU all-reduce over loopback
TCP sockets, incurring kernel socket round-trips and tail wake-up jitter on
the per-step DP metadata sync path. When all ranks of a CPU process group
share a POSIX `/dev/shm` namespace, this module replaces those TCP exchanges
with a double-buffered, cache-line-isolated shared-memory reduction while
falling back transparently to Gloo across nodes or for unsupported tensors.
"""

import contextlib
import os
import sys
import threading
import time
import weakref
from collections.abc import Callable
from datetime import timedelta
from multiprocessing import shared_memory
from unittest.mock import patch

import numpy as np
import torch
from torch.distributed import ProcessGroup

# Dedicated P2P tag immediately preceding _CPU_ALL_REDUCE_TAG_BASE (27100)
# used once per ProcessGroup to rendezvous and verify shared-memory visibility.
_SHM_INIT_TAG = 27099

# Shared-memory layout constants (all 64-byte cache-line aligned to prevent
# false sharing between ranks).
_HEADER_BYTES = 64
_FLAG_STRIDE = 64
_SLOT_BYTES = 4096

# Fixed-size rendezvous message: [name_len (1B), magic (8B), name_utf8 (<=87B)].
_MAGIC_BYTES = 8
_MAX_NAME_BYTES = 87
_INIT_MSG_BYTES = 1 + _MAGIC_BYTES + _MAX_NAME_BYTES

# Spin tightly for the common sub-millisecond case (~10 us); transition to
# short micro-sleeps if a peer is delayed (e.g. busy in prefill/compile) so
# waiting ranks do not peg CPU cores or starve background threads.
_FAST_SPIN_ITERS = 64
_SPIN_TO_SLEEP_THRESHOLD_S = 0.002
_IDLE_POLL_SLEEP_S = 0.0001

_USE_SCHED_YIELD = sys.version_info[:3] >= (3, 11, 1)

_SUPPORTED_DTYPES = frozenset(
    {
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
        torch.float64,
    }
)

_memory_fence_lock = threading.Lock()
_shm_open_lock = threading.Lock()

GlooAllReduceFn = Callable[[torch.Tensor, ProcessGroup, timedelta | None], torch.Tensor]


def _memory_fence() -> None:
    """Full sequential-consistency memory barrier across processes.

    Acquiring and releasing a Python lock issues a full hardware barrier on
    both x86_64 and weak-memory architectures such as ARM64/aarch64 (~20 ns),
    ordering payload writes before generation publication (release) and
    generation observation before reading peer payloads (acquire).
    """
    with _memory_fence_lock:
        pass


def _sched_yield() -> None:
    if _USE_SCHED_YIELD:
        os.sched_yield()
    else:
        time.sleep(0)


def _create_shm(size: int) -> shared_memory.SharedMemory:
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(create=True, size=size, track=False)
    return shared_memory.SharedMemory(create=True, size=size)


def _open_shm(name: str) -> shared_memory.SharedMemory:
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    # Python < 3.13 registers attached segments with the shared
    # resource_tracker even for non-creators, causing duplicate unregister
    # KeyErrors or leak warnings under mp.spawn. Suppress registration while
    # attaching (matching shm_broadcast.py), serialized by a lock.
    with (
        _shm_open_lock,
        patch(
            "multiprocessing.resource_tracker.register",
            lambda *args, **kwargs: None,
        ),
    ):
        return shared_memory.SharedMemory(name=name)


def _close_and_unlink(shm: shared_memory.SharedMemory, unlink: bool) -> None:
    with contextlib.suppress(OSError):
        shm.close()
    if unlink:
        with contextlib.suppress(FileNotFoundError, OSError):
            shm.unlink()


def _remaining_timeout(deadline: float | None) -> timedelta:
    if deadline is None:
        return timedelta(0)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError(
            "Timed out waiting for peers during shared-memory CPU all-reduce init"
        )
    return timedelta(seconds=remaining)


class ShmCpuAllReduce:
    """In-place SUM all-reduce of small CPU tensors over POSIX shared memory.

    Each call writes the local tensor into this rank's slot of one of two
    alternating buffers, issues a release fence, and publishes its monotonic
    generation counter. Once every rank has published the same generation, an
    acquire fence orders subsequent reads and every rank sums all slots in
    fixed rank order `0 .. world_size - 1`, yielding bitwise-identical
    results across ranks for both integer and floating-point tensors.

    Double buffering guarantees a fast rank running one call ahead can never
    overwrite a slot still being read by a slower rank: advancing to call
    `g + 2` requires first observing every peer reach call `g + 1`.
    """

    def __init__(
        self, shm: shared_memory.SharedMemory, rank: int, world_size: int
    ) -> None:
        assert shm.buf is not None
        self._shm: shared_memory.SharedMemory | None = shm
        self.rank = rank
        self.world_size = world_size
        self._generation = 0
        self._closed = False
        self._flags: np.ndarray | None = np.ndarray(
            (world_size,),
            dtype=np.int64,
            buffer=shm.buf,
            offset=_HEADER_BYTES,
            strides=(_FLAG_STRIDE,),
        )
        self._slots: np.ndarray | None = np.ndarray(
            (2, world_size, _SLOT_BYTES),
            dtype=np.uint8,
            buffer=shm.buf,
            offset=_HEADER_BYTES + world_size * _FLAG_STRIDE,
        )

    @staticmethod
    def supports(tensor: torch.Tensor) -> bool:
        return (
            tensor.device.type == "cpu"
            and tensor.dtype in _SUPPORTED_DTYPES
            and tensor.is_contiguous()
            and not tensor.requires_grad
            and tensor.numel() * tensor.element_size() <= _SLOT_BYTES
        )

    @classmethod
    def try_create(
        cls,
        group: ProcessGroup,
        gloo_all_reduce_fn: GlooAllReduceFn,
        timeout: timedelta | None = None,
    ) -> "ShmCpuAllReduce | None":
        """Collectively establish a shared-memory segment if all ranks share a node.

        Uses only `group.rank()`, `group.size()`, `group.send()`,
        `group.recv()`, and `gloo_all_reduce_fn`, so it works with both
        registered and stateless (unregistered) Gloo process groups.
        Returns `None` on all ranks if shared memory is unavailable or peers
        span multiple nodes/IPC namespaces.
        """
        if os.name != "posix":
            return None
        world_size = group.size()
        if world_size <= 1:
            return None

        rank = group.rank()
        total_size = _HEADER_BYTES + world_size * (_FLAG_STRIDE + 2 * _SLOT_BYTES)
        deadline = (
            time.monotonic() + timeout.total_seconds()
            if timeout is not None and timeout > timedelta(0)
            else None
        )

        msg = torch.zeros(_INIT_MSG_BYTES, dtype=torch.uint8)
        shm: shared_memory.SharedMemory | None = None
        created = False

        try:
            if rank == 0:
                magic = os.urandom(_MAGIC_BYTES)
                try:
                    shm = _create_shm(total_size)
                    created = True
                    assert shm.buf is not None
                    header_and_flags = _HEADER_BYTES + world_size * _FLAG_STRIDE
                    shm.buf[:header_and_flags] = bytes(header_and_flags)
                    shm.buf[:_MAGIC_BYTES] = magic
                    name_bytes = shm.name.encode("utf-8")
                    if len(name_bytes) <= _MAX_NAME_BYTES:
                        msg[0] = len(name_bytes)
                        msg[1 : 1 + _MAGIC_BYTES] = torch.tensor(
                            list(magic), dtype=torch.uint8
                        )
                        msg[1 + _MAGIC_BYTES : 1 + _MAGIC_BYTES + len(name_bytes)] = (
                            torch.tensor(list(name_bytes), dtype=torch.uint8)
                        )
                    else:
                        _close_and_unlink(shm, unlink=True)
                        shm = None
                        created = False
                except OSError:
                    if shm is not None:
                        _close_and_unlink(shm, unlink=created)
                        shm = None
                        created = False

                works = [
                    group.send([msg], peer, _SHM_INIT_TAG)
                    for peer in range(1, world_size)
                ]
                for work in works:
                    work.wait(_remaining_timeout(deadline))
            else:
                work = group.recv([msg], 0, _SHM_INIT_TAG)
                work.wait(_remaining_timeout(deadline))
                name_len = int(msg[0].item())
                if 0 < name_len <= _MAX_NAME_BYTES:
                    magic = bytes(msg[1 : 1 + _MAGIC_BYTES].tolist())
                    name = bytes(
                        msg[1 + _MAGIC_BYTES : 1 + _MAGIC_BYTES + name_len].tolist()
                    ).decode("utf-8")
                    try:
                        cand = _open_shm(name)
                        if (
                            cand.buf is not None
                            and cand.size >= total_size
                            and bytes(cand.buf[:_MAGIC_BYTES]) == magic
                        ):
                            shm = cand
                        else:
                            cand.close()
                    except OSError:
                        shm = None

            # Collective agreement + barrier: every peer has either mapped the
            # segment or failed before rank 0 unlinks the /dev/shm entry.
            ok = torch.tensor([1 if shm is not None else 0], dtype=torch.int32)
            rem = _remaining_timeout(deadline) if deadline is not None else None
            gloo_all_reduce_fn(ok, group, rem)
            all_ok = int(ok.item()) == world_size
        except BaseException:
            if shm is not None:
                _close_and_unlink(shm, unlink=created)
            raise

        if created and shm is not None:
            # Every peer holds an open mapping now; unlinking immediately ensures
            # nothing leaks in /dev/shm even if workers are killed with SIGKILL.
            with contextlib.suppress(FileNotFoundError, OSError):
                shm.unlink()

        if not all_ok or shm is None:
            if shm is not None:
                with contextlib.suppress(OSError):
                    shm.close()
            return None

        return cls(shm=shm, rank=rank, world_size=world_size)

    def all_reduce_(
        self, tensor: torch.Tensor, timeout: timedelta | None = None
    ) -> torch.Tensor:
        assert not self._closed
        assert self._flags is not None and self._slots is not None
        assert self.supports(tensor), "only small contiguous CPU tensors are supported"

        self._generation += 1
        generation = self._generation
        values = tensor.view(-1).numpy()
        raw = values.view(np.uint8)
        slots = self._slots[generation & 1]
        if raw.size:
            slots[self.rank, : raw.size] = raw

        # Release barrier: ensure slot writes are visible before flag update.
        _memory_fence()
        self._flags[self.rank] = generation

        timeout_s = (
            timeout.total_seconds()
            if timeout is not None and timeout > timedelta(0)
            else None
        )
        spin_count = 0
        start_time: float | None = None
        while not (self._flags >= generation).all():
            spin_count += 1
            if spin_count < _FAST_SPIN_ITERS:
                _sched_yield()
                continue
            now = time.monotonic()
            if start_time is None:
                start_time = now
            elapsed = now - start_time
            if timeout_s is not None and elapsed >= timeout_s:
                raise RuntimeError(
                    f"Timed out after {timeout_s:.1f}s waiting for peers in "
                    "shared-memory CPU all-reduce"
                )
            if elapsed < _SPIN_TO_SLEEP_THRESHOLD_S:
                _sched_yield()
            else:
                time.sleep(_IDLE_POLL_SLEEP_S)

        # Acquire barrier: ensure flag observation precedes reading peer slots.
        _memory_fence()
        if raw.size:
            rows = slots[:, : raw.size].view(values.dtype)
            values[:] = rows.sum(axis=0, dtype=values.dtype)
        return tensor

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Drop NumPy views holding exported buffer pointers before closing shm.
        self._flags = None
        self._slots = None
        if self._shm is not None:
            with contextlib.suppress(OSError):
                self._shm.close()
            self._shm = None

    def __del__(self) -> None:
        self.close()




# --- D15_FAST_DP_SYNC ---
import hashlib as _d15_hashlib
import select as _d15_select
import socket as _d15_socket
import struct as _d15_struct

# Dedicated P2P tags below _SHM_INIT_TAG (27099) for hierarchical rendezvous.
_HSHM_TAG_NODE = 27095
_HSHM_TAG_TOPO = 27096
_HSHM_TAG_SHM = 27097
_HSHM_TAG_MESH = 27098
_HSHM_NET_SPIN_THRESHOLD_S = 0.002


def _d15_fast_dp_sync_enabled() -> bool:
    return os.environ.get("VLLM_D15_FAST_DP_SYNC", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _d15_local_node_fingerprint(rank: int, world_size: int) -> bytes:
    """16-byte stable per-node fingerprint (with optional virtual-node hook
    `VLLM_D15_FAST_DP_SYNC_FORCE_VIRTUAL_NODES` for single-host L0 testing)."""
    vnodes = int(os.environ.get("VLLM_D15_FAST_DP_SYNC_FORCE_VIRTUAL_NODES", "0") or 0)
    if vnodes > 1 and world_size >= vnodes:
        per = (world_size + vnodes - 1) // vnodes
        key = f"virtual-node-{rank // per}"
        return _d15_hashlib.sha256(key.encode("utf-8")).digest()[:16]
    boot_id = ""
    with contextlib.suppress(OSError):
        with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as f:
            boot_id = f.read().strip()
    key = f"{boot_id}|{_d15_socket.gethostname()}"
    return _d15_hashlib.sha256(key.encode("utf-8")).digest()[:16]


def _d15_resolve_bind_ipv4() -> str:
    """Resolve IPv4 address for inter-node leader mesh.

    Priority:
      1. `VLLM_D15_DP_SYNC_IFNAME` (e.g. RoCEv2 Ethernet interface)
      2. `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` (first non-excluded iface)
      3. Hostname IPv4 (or 127.0.0.1 if virtual-node test mode).
    """
    if int(os.environ.get("VLLM_D15_FAST_DP_SYNC_FORCE_VIRTUAL_NODES", "0") or 0) > 1:
        return "127.0.0.1"
    for env_key in (
        "VLLM_D15_DP_SYNC_IFNAME",
        "NCCL_SOCKET_IFNAME",
        "GLOO_SOCKET_IFNAME",
    ):
        raw = os.environ.get(env_key, "").strip()
        if not raw or raw.startswith("^"):
            continue
        iface = raw.split(",")[0].strip()
        if not iface:
            continue
        ip = _d15_ipv4_for_interface(iface)
        if ip is not None:
            return ip
    with contextlib.suppress(OSError):
        ip = _d15_socket.gethostbyname(_d15_socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    return "127.0.0.1"


def _d15_ipv4_for_interface(ifname: str) -> str | None:
    if sys.platform != "linux":
        return None
    try:
        import fcntl

        s = _d15_socket.socket(_d15_socket.AF_INET, _d15_socket.SOCK_DGRAM)
        try:
            res = fcntl.ioctl(
                s.fileno(),
                0x8915,  # SIOCGIFADDR
                _d15_struct.pack("256s", ifname.encode("utf-8")[:15]),
            )
            return _d15_socket.inet_ntoa(res[20:24])
        finally:
            s.close()
    except OSError:
        return None


def _d15_tune_socket(sock: _d15_socket.socket) -> None:
    sock.setsockopt(_d15_socket.IPPROTO_TCP, _d15_socket.TCP_NODELAY, 1)
    if hasattr(_d15_socket, "TCP_QUICKACK"):
        with contextlib.suppress(OSError):
            sock.setsockopt(_d15_socket.IPPROTO_TCP, _d15_socket.TCP_QUICKACK, 1)
    # Linux SO_BUSY_POLL (46): reduce softirq wakeup latency on leader sockets.
    if sys.platform == "linux":
        with contextlib.suppress(OSError):
            sock.setsockopt(_d15_socket.SOL_SOCKET, 46, 50)


def _d15_send_all(
    sock: _d15_socket.socket, data: bytes | memoryview, deadline: float | None
) -> None:
    view = memoryview(data)
    sent = 0
    total = len(view)
    while sent < total:
        try:
            n = sock.send(view[sent:])
            if n == 0:
                raise RuntimeError("Peer closed DP sync socket during send")
            sent += n
        except BlockingIOError:
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError("Timed out sending on DP sync socket") from None
            _sched_yield()


def _d15_recv_exact(
    sock: _d15_socket.socket, nbytes: int, deadline: float | None
) -> bytes:
    buf = bytearray(nbytes)
    view = memoryview(buf)
    got = 0
    while got < nbytes:
        try:
            n = sock.recv_into(view[got:])
            if n == 0:
                raise RuntimeError("Peer closed DP sync socket during recv")
            got += n
        except BlockingIOError:
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError("Timed out receiving on DP sync socket") from None
            _sched_yield()
    return bytes(buf)


class HierarchicalShmCpuAllReduce:
    """Deadlock-free, zero-GPU-SM multi-node CPU all-reduce for small tensors.

    Phase 1 (intra-node): lock-free POSIX `/dev/shm` gather+reduce (`local_size -> 1`).
    Phase 2 (inter-node): leader-only persistent non-blocking TCP full-mesh
        1-RTT all-to-all (`TCP_NODELAY` + `TCP_QUICKACK` + `SO_BUSY_POLL`,
        only `N_nodes` leaders instead of `dp_size` processes).
    Phase 3 (intra-node): lock-free POSIX `/dev/shm` broadcast (`1 -> local_size`).

    Double buffering guarantees race-free pipelining without extra barriers, and
    fixed-order summation (`node_idx 0..N_nodes-1`, `local_rank 0..local_size-1`)
    yields bitwise-identical results across all ranks.
    """

    def __init__(
        self,
        *,
        shm: shared_memory.SharedMemory,
        local_rank: int,
        local_size: int,
        node_idx: int,
        num_nodes: int,
        peer_sockets: dict[int, _d15_socket.socket] | None = None,
    ) -> None:
        self._shm: shared_memory.SharedMemory | None = shm
        self.local_rank = local_rank
        self.local_size = local_size
        self.node_idx = node_idx
        self.num_nodes = num_nodes
        self._generation = 0
        self._closed = False
        self._peer_sockets: dict[int, _d15_socket.socket] = peer_sockets or {}
        self._quickack = getattr(_d15_socket, "TCP_QUICKACK", None)
        assert shm.buf is not None
        # Layout:
        # [0..64): header (magic)
        # [64..64 + local_size*64): in_flags[local_size] (64B stride)
        # [64 + local_size*64 .. +64): out_flag[1] (64B)
        # in_slots[2, local_size, _SLOT_BYTES]
        # out_slots[2, _SLOT_BYTES]
        in_flags_off = _HEADER_BYTES
        out_flag_off = in_flags_off + local_size * _FLAG_STRIDE
        in_slots_off = out_flag_off + _FLAG_STRIDE
        out_slots_off = in_slots_off + 2 * local_size * _SLOT_BYTES
        self._in_flags: np.ndarray | None = np.ndarray(
            (local_size,),
            dtype=np.int64,
            buffer=shm.buf,
            offset=in_flags_off,
            strides=(_FLAG_STRIDE,),
        )
        self._out_flag: np.ndarray | None = np.ndarray(
            (1,),
            dtype=np.int64,
            buffer=shm.buf,
            offset=out_flag_off,
        )
        self._in_slots: np.ndarray | None = np.ndarray(
            (2, local_size, _SLOT_BYTES),
            dtype=np.uint8,
            buffer=shm.buf,
            offset=in_slots_off,
        )
        self._out_slots: np.ndarray | None = np.ndarray(
            (2, _SLOT_BYTES),
            dtype=np.uint8,
            buffer=shm.buf,
            offset=out_slots_off,
        )
        # Pre-allocated scratch buffers for leader inter-node exchange.
        self._peer_bufs: dict[int, bytearray] = {
            n: bytearray(8 + _SLOT_BYTES) for n in self._peer_sockets
        }
        self._send_buf = bytearray(8 + _SLOT_BYTES)

    @staticmethod
    def supports(tensor: torch.Tensor) -> bool:
        return ShmCpuAllReduce.supports(tensor)

    @classmethod
    def try_create(
        cls,
        group: ProcessGroup,
        gloo_all_reduce_fn: GlooAllReduceFn,
        timeout: timedelta | None = None,
    ) -> "HierarchicalShmCpuAllReduce | None":
        if os.name != "posix" or not _d15_fast_dp_sync_enabled():
            return None
        world_size = group.size()
        if world_size <= 1:
            return None
        rank = group.rank()
        deadline = (
            time.monotonic() + timeout.total_seconds()
            if timeout is not None and timeout > timedelta(0)
            else None
        )

        # Step 1: Discover node grouping via rank 0 over P2P.
        fp = _d15_local_node_fingerprint(rank, world_size)
        fp_t = torch.tensor(list(fp), dtype=torch.uint8)
        if rank == 0:
            all_fps = [fp]
            for peer in range(1, world_size):
                buf = torch.zeros(16, dtype=torch.uint8)
                group.recv([buf], peer, _HSHM_TAG_NODE).wait(
                    _remaining_timeout(deadline)
                )
                all_fps.append(bytes(buf.tolist()))
            node_order: list[bytes] = []
            node_members: dict[bytes, list[int]] = {}
            for r, r_fp in enumerate(all_fps):
                if r_fp not in node_members:
                    node_order.append(r_fp)
                    node_members[r_fp] = []
                node_members[r_fp].append(r)
            num_nodes = len(node_order)
            # Encode topo: [num_nodes, node_idx[0..W-1], local_rank[0..W-1],
            #               local_size[0..W-1], leader_rank[0..N-1]]
            topo_list = [num_nodes]
            r_node = [0] * world_size
            r_lrank = [0] * world_size
            r_lsize = [0] * world_size
            leaders = [0] * num_nodes
            for ni, nfp in enumerate(node_order):
                members = node_members[nfp]
                leaders[ni] = members[0]
                for li, mr in enumerate(members):
                    r_node[mr] = ni
                    r_lrank[mr] = li
                    r_lsize[mr] = len(members)
            topo_list.extend(r_node)
            topo_list.extend(r_lrank)
            topo_list.extend(r_lsize)
            topo_list.extend(leaders)
            # Pad to fixed size 1 + 4 * world_size so peers know recv length.
            topo_list.extend([0] * (1 + 4 * world_size - len(topo_list)))
            topo_t = torch.tensor(topo_list, dtype=torch.int32)
            works = [
                group.send([topo_t], peer, _HSHM_TAG_TOPO)
                for peer in range(1, world_size)
            ]
            for w in works:
                w.wait(_remaining_timeout(deadline))
        else:
            group.send([fp_t], 0, _HSHM_TAG_NODE).wait(_remaining_timeout(deadline))
            topo_t = torch.zeros(1 + 4 * world_size, dtype=torch.int32)
            group.recv([topo_t], 0, _HSHM_TAG_TOPO).wait(_remaining_timeout(deadline))

        topo = topo_t.tolist()
        num_nodes = topo[0]
        if num_nodes <= 1 or num_nodes > 64:
            return None
        r_node = topo[1 : 1 + world_size]
        r_lrank = topo[1 + world_size : 1 + 2 * world_size]
        r_lsize = topo[1 + 2 * world_size : 1 + 3 * world_size]
        leaders = topo[1 + 3 * world_size : 1 + 3 * world_size + num_nodes]

        node_idx = r_node[rank]
        local_rank = r_lrank[rank]
        local_size = r_lsize[rank]
        my_leader = leaders[node_idx]
        my_members = [r for r in range(world_size) if r_node[r] == node_idx]

        # Step 2: Intra-node POSIX /dev/shm rendezvous per node.
        total_shm_size = (
            _HEADER_BYTES
            + (local_size + 1) * _FLAG_STRIDE
            + (2 * local_size + 2) * _SLOT_BYTES
        )
        shm: shared_memory.SharedMemory | None = None
        created_shm = False
        listen_sock: _d15_socket.socket | None = None
        peer_sockets: dict[int, _d15_socket.socket] = {}
        local_ok = False

        try:
            msg = torch.zeros(_INIT_MSG_BYTES, dtype=torch.uint8)
            if local_rank == 0:
                magic = os.urandom(_MAGIC_BYTES)
                try:
                    shm = _create_shm(total_shm_size)
                    created_shm = True
                    assert shm.buf is not None
                    hdr_sz = _HEADER_BYTES + (local_size + 1) * _FLAG_STRIDE
                    shm.buf[:hdr_sz] = bytes(hdr_sz)
                    shm.buf[:_MAGIC_BYTES] = magic
                    name_bytes = shm.name.encode("utf-8")
                    if len(name_bytes) <= _MAX_NAME_BYTES:
                        msg[0] = len(name_bytes)
                        msg[1 : 1 + _MAGIC_BYTES] = torch.tensor(
                            list(magic), dtype=torch.uint8
                        )
                        msg[1 + _MAGIC_BYTES : 1 + _MAGIC_BYTES + len(name_bytes)] = (
                            torch.tensor(list(name_bytes), dtype=torch.uint8)
                        )
                    else:
                        _close_and_unlink(shm, unlink=True)
                        shm = None
                        created_shm = False
                except OSError:
                    if shm is not None:
                        _close_and_unlink(shm, unlink=created_shm)
                        shm = None
                        created_shm = False
                works = [
                    group.send([msg], peer, _HSHM_TAG_SHM)
                    for peer in my_members
                    if peer != rank
                ]
                for w in works:
                    w.wait(_remaining_timeout(deadline))
            else:
                group.recv([msg], my_leader, _HSHM_TAG_SHM).wait(
                    _remaining_timeout(deadline)
                )
                name_len = int(msg[0].item())
                if 0 < name_len <= _MAX_NAME_BYTES:
                    magic = bytes(msg[1 : 1 + _MAGIC_BYTES].tolist())
                    name = bytes(
                        msg[1 + _MAGIC_BYTES : 1 + _MAGIC_BYTES + name_len].tolist()
                    ).decode("utf-8")
                    try:
                        cand = _open_shm(name)
                        if (
                            cand.buf is not None
                            and cand.size >= total_shm_size
                            and bytes(cand.buf[:_MAGIC_BYTES]) == magic
                        ):
                            shm = cand
                        else:
                            cand.close()
                    except OSError:
                        shm = None

            # Step 3: Leader-only persistent TCP full mesh.
            mesh_ok = True
            if local_rank == 0:
                try:
                    bind_ip = _d15_resolve_bind_ipv4()
                    listen_sock = _d15_socket.socket(
                        _d15_socket.AF_INET, _d15_socket.SOCK_STREAM
                    )
                    listen_sock.setsockopt(
                        _d15_socket.SOL_SOCKET, _d15_socket.SO_REUSEADDR, 1
                    )
                    listen_sock.bind((bind_ip, 0))
                    listen_sock.listen(num_nodes)
                    port = int(listen_sock.getsockname()[1])
                    ip_bytes = _d15_socket.inet_aton(bind_ip)
                    ep = _d15_struct.pack("!4sH", ip_bytes, port)
                except OSError:
                    ep = bytes(6)
                    mesh_ok = False

                ep_t = torch.tensor(list(ep), dtype=torch.uint8)
                endpoints: dict[int, tuple[str, int]] = {}
                recv_bufs: dict[int, torch.Tensor] = {}
                works = []
                for ni, ldr in enumerate(leaders):
                    if ni == node_idx:
                        if mesh_ok:
                            endpoints[ni] = (bind_ip, port)
                        continue
                    rbuf = torch.zeros(6, dtype=torch.uint8)
                    recv_bufs[ni] = rbuf
                    works.append(group.recv([rbuf], ldr, _HSHM_TAG_MESH))
                for ni, ldr in enumerate(leaders):
                    if ni != node_idx:
                        works.append(group.send([ep_t], ldr, _HSHM_TAG_MESH))
                for w in works:
                    w.wait(_remaining_timeout(deadline))
                for ni, rbuf in recv_bufs.items():
                    raw_ep = bytes(rbuf.tolist())
                    peer_ip_b, peer_port = _d15_struct.unpack("!4sH", raw_ep)
                    if peer_port == 0:
                        mesh_ok = False
                    else:
                        endpoints[ni] = (_d15_socket.inet_ntoa(peer_ip_b), peer_port)

                if mesh_ok and listen_sock is not None:
                    # Connect to higher-indexed leaders; accept from lower-indexed.
                    try:
                        # Start non-blocking connects or sequential connect/accept.
                        # To avoid connect/accept ordering deadlock, connect to all
                        # higher nodes after listening, and accept from lower nodes.
                        listen_sock.settimeout(
                            max(1.0, (deadline - time.monotonic()))
                            if deadline is not None
                            else 15.0
                        )
                        for peer_ni in range(node_idx + 1, num_nodes):
                            pip, pport = endpoints[peer_ni]
                            cs = _d15_socket.create_connection(
                                (pip, pport),
                                timeout=(
                                    max(1.0, deadline - time.monotonic())
                                    if deadline is not None
                                    else 15.0
                                ),
                            )
                            _d15_tune_socket(cs)
                            cs.sendall(_d15_struct.pack("!I", node_idx))
                            cs.setblocking(False)
                            peer_sockets[peer_ni] = cs
                        for _ in range(node_idx):
                            conn, _ = listen_sock.accept()
                            _d15_tune_socket(conn)
                            conn.setblocking(False)
                            hdr = _d15_recv_exact(conn, 4, deadline)
                            (peer_ni,) = _d15_struct.unpack("!I", hdr)
                            peer_sockets[peer_ni] = conn
                        if len(peer_sockets) != num_nodes - 1:
                            mesh_ok = False
                    except (OSError, RuntimeError):
                        mesh_ok = False
                if listen_sock is not None:
                    with contextlib.suppress(OSError):
                        listen_sock.close()
                    listen_sock = None

            local_ok = (shm is not None) and mesh_ok
            ok_t = torch.tensor([1 if local_ok else 0], dtype=torch.int32)
            rem = _remaining_timeout(deadline) if deadline is not None else None
            gloo_all_reduce_fn(ok_t, group, rem)
            all_ok = int(ok_t.item()) == world_size
        except BaseException:
            if listen_sock is not None:
                with contextlib.suppress(OSError):
                    listen_sock.close()
            for s in peer_sockets.values():
                with contextlib.suppress(OSError):
                    s.close()
            if shm is not None:
                _close_and_unlink(shm, unlink=created_shm)
            raise

        if created_shm and shm is not None:
            with contextlib.suppress(FileNotFoundError, OSError):
                shm.unlink()

        if not all_ok or shm is None:
            for s in peer_sockets.values():
                with contextlib.suppress(OSError):
                    s.close()
            if shm is not None:
                with contextlib.suppress(OSError):
                    shm.close()
            return None

        return cls(
            shm=shm,
            local_rank=local_rank,
            local_size=local_size,
            node_idx=node_idx,
            num_nodes=num_nodes,
            peer_sockets=peer_sockets if local_rank == 0 else None,
        )

    def _leader_exchange(
        self, local_sum: np.ndarray, generation: int, timeout_s: float | None
    ) -> np.ndarray:
        raw = local_sum.view(np.uint8)
        nbytes = int(raw.size)
        msg_len = 8 + nbytes
        _d15_struct.pack_into("<Q", self._send_buf, 0, generation)
        if nbytes:
            self._send_buf[8:msg_len] = raw.tobytes()
        send_mv = memoryview(self._send_buf)[:msg_len]

        deadline = (
            time.monotonic() + timeout_s if timeout_s is not None else None
        )
        # Blast all sends simultaneously (1 RTT across all peer leaders).
        for peer_ni in sorted(self._peer_sockets):
            _d15_send_all(self._peer_sockets[peer_ni], send_mv, deadline)

        # Busy-poll non-blocking recvs from all peer leaders; fall back to
        # select() after _HSHM_NET_SPIN_THRESHOLD_S to avoid CPU burn on stalls.
        pending = {peer_ni: 0 for peer_ni in self._peer_sockets}
        start_time: float | None = None
        spin = 0
        while pending:
            progressed = False
            done_peers: list[int] = []
            for peer_ni, got in pending.items():
                sock = self._peer_sockets[peer_ni]
                buf = self._peer_bufs[peer_ni]
                mv = memoryview(buf)
                while got < msg_len:
                    try:
                        n = sock.recv_into(mv[got:msg_len])
                        if n == 0:
                            raise RuntimeError(
                                f"DP sync peer node {peer_ni} closed connection"
                            )
                        got += n
                        progressed = True
                    except BlockingIOError:
                        break
                if self._quickack is not None and progressed:
                    with contextlib.suppress(OSError):
                        sock.setsockopt(
                            _d15_socket.IPPROTO_TCP, self._quickack, 1
                        )
                pending[peer_ni] = got
                if got >= msg_len:
                    done_peers.append(peer_ni)
            for peer_ni in done_peers:
                del pending[peer_ni]
            if not pending:
                break
            if progressed:
                continue
            spin += 1
            if spin < _FAST_SPIN_ITERS:
                continue
            now = time.monotonic()
            if start_time is None:
                start_time = now
            elapsed = now - start_time
            if timeout_s is not None and elapsed >= timeout_s:
                raise RuntimeError(
                    f"Timed out after {timeout_s:.1f}s waiting for peer nodes in "
                    "hierarchical CPU all-reduce"
                )
            if elapsed < _HSHM_NET_SPIN_THRESHOLD_S:
                _sched_yield()
            else:
                socks = [self._peer_sockets[p] for p in pending]
                wait = _IDLE_POLL_SLEEP_S
                if deadline is not None:
                    wait = min(wait, max(0.0, deadline - now))
                _d15_select.select(socks, [], [], wait)

        # Sum in fixed node_idx order (0..num_nodes-1) for bitwise determinism.
        total = np.zeros_like(local_sum)
        for ni in range(self.num_nodes):
            if ni == self.node_idx:
                total += local_sum
            else:
                buf = self._peer_bufs[ni]
                (peer_gen,) = _d15_struct.unpack_from("<Q", buf, 0)
                if peer_gen != generation:
                    raise RuntimeError(
                        f"DP sync generation mismatch from node {ni}: "
                        f"got {peer_gen}, expected {generation}"
                    )
                if nbytes:
                    peer_arr = np.frombuffer(
                        buf, dtype=local_sum.dtype, count=local_sum.size, offset=8
                    )
                    total += peer_arr
        return total

    def all_reduce_(
        self, tensor: torch.Tensor, timeout: timedelta | None = None
    ) -> torch.Tensor:
        assert not self._closed
        assert (
            self._in_flags is not None
            and self._out_flag is not None
            and self._in_slots is not None
            and self._out_slots is not None
        )
        assert self.supports(tensor), "only small contiguous CPU tensors are supported"

        self._generation += 1
        generation = self._generation
        slot_idx = generation & 1
        values = tensor.view(-1).numpy()
        raw = values.view(np.uint8)
        nbytes = int(raw.size)

        # Phase 1: Intra-node write to own input slot + publish generation.
        in_slots = self._in_slots[slot_idx]
        if nbytes:
            in_slots[self.local_rank, :nbytes] = raw
        _memory_fence()
        self._in_flags[self.local_rank] = generation

        timeout_s = (
            timeout.total_seconds()
            if timeout is not None and timeout > timedelta(0)
            else None
        )

        if self.local_rank == 0:
            # Wait for all local ranks to publish.
            spin = 0
            start_time: float | None = None
            while not (self._in_flags >= generation).all():
                spin += 1
                if spin < _FAST_SPIN_ITERS:
                    _sched_yield()
                    continue
                now = time.monotonic()
                if start_time is None:
                    start_time = now
                elapsed = now - start_time
                if timeout_s is not None and elapsed >= timeout_s:
                    raise RuntimeError(
                        f"Timed out after {timeout_s:.1f}s waiting for local peers "
                        "in hierarchical CPU all-reduce"
                    )
                if elapsed < _SPIN_TO_SLEEP_THRESHOLD_S:
                    _sched_yield()
                else:
                    time.sleep(_IDLE_POLL_SLEEP_S)
            _memory_fence()
            if nbytes:
                rows = in_slots[:, :nbytes].view(values.dtype)
                local_sum = rows.sum(axis=0, dtype=values.dtype)
            else:
                local_sum = values.copy()

            # Phase 2: Leader-only 1-RTT inter-node all-to-all.
            total = self._leader_exchange(local_sum, generation, timeout_s)

            # Phase 3: Intra-node broadcast via SHM output slot.
            if nbytes:
                self._out_slots[slot_idx, :nbytes] = total.view(np.uint8)
                values[:] = total
            _memory_fence()
            self._out_flag[0] = generation
        else:
            # Follower waits for leader's output broadcast.
            spin = 0
            start_time = None
            while self._out_flag[0] < generation:
                spin += 1
                if spin < _FAST_SPIN_ITERS:
                    _sched_yield()
                    continue
                now = time.monotonic()
                if start_time is None:
                    start_time = now
                elapsed = now - start_time
                if timeout_s is not None and elapsed >= timeout_s:
                    raise RuntimeError(
                        f"Timed out after {timeout_s:.1f}s waiting for local leader "
                        "in hierarchical CPU all-reduce"
                    )
                if elapsed < _SPIN_TO_SLEEP_THRESHOLD_S:
                    _sched_yield()
                else:
                    time.sleep(_IDLE_POLL_SLEEP_S)
            _memory_fence()
            if nbytes:
                values[:] = self._out_slots[slot_idx, :nbytes].view(values.dtype)
        return tensor

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for s in self._peer_sockets.values():
            with contextlib.suppress(OSError):
                s.close()
        self._peer_sockets.clear()
        self._in_flags = None
        self._out_flag = None
        self._in_slots = None
        self._out_slots = None
        if self._shm is not None:
            with contextlib.suppress(OSError):
                self._shm.close()
            self._shm = None

    def __del__(self) -> None:
        self.close()


_SHM_ALL_REDUCE_CACHE: weakref.WeakKeyDictionary[
    ProcessGroup, ShmCpuAllReduce | HierarchicalShmCpuAllReduce | None
] = weakref.WeakKeyDictionary()


def get_shm_cpu_all_reduce(
    group: ProcessGroup,
    gloo_all_reduce_fn: GlooAllReduceFn,
    timeout: timedelta | None = None,
    *,
    allow_uncached: bool = False,
) -> ShmCpuAllReduce | HierarchicalShmCpuAllReduce | None:
    """Return a cached `ShmCpuAllReduce` for `group` (or `None` if unusable).

    Caches per `ProcessGroup` via a `WeakKeyDictionary` so stateless groups
    automatically release their shared-memory mapping when garbage-collected.
    If `group` is not weak-referenceable, returns `None` unless
    `allow_uncached=True` (used when `GroupCoordinator` owns the lifetime).
    """
    try:
        if group in _SHM_ALL_REDUCE_CACHE:
            return _SHM_ALL_REDUCE_CACHE[group]
        weakref_supported = True
    except TypeError:
        weakref_supported = False
        if not allow_uncached:
            return None

    # Skip single-node SHM when virtual-node test mode forces multi-node path.
    force_vnodes = (
        int(os.environ.get("VLLM_D15_FAST_DP_SYNC_FORCE_VIRTUAL_NODES", "0") or 0) > 1
    )
    shm: ShmCpuAllReduce | HierarchicalShmCpuAllReduce | None = (
        None
        if force_vnodes
        else ShmCpuAllReduce.try_create(group, gloo_all_reduce_fn, timeout=timeout)
    )
    if shm is None and _d15_fast_dp_sync_enabled():
        shm = HierarchicalShmCpuAllReduce.try_create(
            group, gloo_all_reduce_fn, timeout=timeout
        )
    if weakref_supported:
        _SHM_ALL_REDUCE_CACHE[group] = shm
        if shm is not None:
            weakref.finalize(group, shm.close)
    return shm


def release_shm_cpu_all_reduce(group: ProcessGroup | None) -> None:
    """Close and evict any cached `ShmCpuAllReduce` associated with `group`."""
    if group is None:
        return
    try:
        shm = _SHM_ALL_REDUCE_CACHE.pop(group, None)
    except TypeError:
        return
    if shm is not None:
        shm.close()
