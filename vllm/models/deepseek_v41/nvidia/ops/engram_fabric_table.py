# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram tables in host-NUMA cuMem, shared by FABRIC handle or POSIX FD.

Host tables: one copy in host-NUMA memory per node-local DP group, which GPUs
map with 2 MiB pages instead of /dev/shm's 64 KiB pages, reducing TLB misses
and avoiding MADV_COLLAPSE fragmentation fallback.

On NVLink/IMEX systems, chunks are shared via `CU_MEM_HANDLE_TYPE_FABRIC`.
On PCIe systems without FABRIC handles (e.g. SM120 / RTX PRO 6000), chunks are
shared across co-located DP ranks via `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`
passed over a private Unix domain socket (`SCM_RIGHTS`).
"""

import ctypes
import os
import shutil
import socket
import tempfile
import weakref
from functools import cache
from types import SimpleNamespace
from typing import NamedTuple

import torch
from cuda.bindings import driver as cu

import vllm.envs as envs
from vllm.distributed.device_communicators.shm_broadcast import SHM_PATH
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import init_logger
from vllm.models.deepseek_v41.common.engram import (
    describe_error,
    gather_errors,
)
from vllm.utils.cpu_resource_utils import get_memory_node_info
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

FABRIC_HANDLE = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
POSIX_FD_HANDLE = (
    cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
)
# Host tables are created in chunks, so the creator stops before draining its node.
CHUNK_BYTES = 2 << 30
# Fraction of the NUMA node left to other allocations.
NUMA_RESERVE_FRACTION = 0.05
SOCKET_TIMEOUT_S = 120.0
FD_BATCH_SIZE = 16


class ExportedHostTable(NamedTuple):
    """What another rank needs to map a host table."""

    numa_nodes: tuple[int, ...]
    padded_bytes: int
    granularity: int
    handle_kind: str
    fabric_handles: list[bytes]
    socket_path: str


def _posix_fd_enabled() -> bool:
    return envs.VLLM_ENGRAM_CUMEM_POSIX_FD


def _chunk_ranges(padded_bytes: int) -> list[tuple[int, int]]:
    return [
        (offset, min(CHUNK_BYTES, padded_bytes - offset))
        for offset in range(0, padded_bytes, CHUNK_BYTES)
    ]


def _call_driver(fn, *args):
    """Call a CUDA driver API and return its result, raising on failure."""
    error, *result = fn(*args)
    if error != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{fn.__name__} failed: {error.name}")
    return result[0] if result else None


def _gpu_numa_node() -> int:
    return _call_driver(
        cu.cuDeviceGetAttribute,
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
        torch.accelerator.current_device_index(),
    )


def _host_allocation_prop(
    numa_node: int, handle_type=FABRIC_HANDLE
) -> cu.CUmemAllocationProp:
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    prop.location.id = numa_node
    prop.requestedHandleTypes = handle_type
    return prop


def _allocation_granularity(prop: cu.CUmemAllocationProp) -> int:
    return _call_driver(cu.cuMemGetAllocationGranularity, prop, 0)


def _export_fabric_handle(handle) -> bytes:
    exported = _call_driver(cu.cuMemExportToShareableHandle, handle, FABRIC_HANDLE, 0)
    return bytes(exported.data)


def _export_posix_fd(handle) -> int:
    exported = _call_driver(cu.cuMemExportToShareableHandle, handle, POSIX_FD_HANDLE, 0)
    return int(exported)


def _release(handles: list) -> None:
    for handle in handles:
        cu.cuMemRelease(handle)


def _close(fds: list[int]) -> None:
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass


def _read_write_access(location_type, location_id: int) -> cu.CUmemAccessDesc:
    access = cu.CUmemAccessDesc()
    access.location.type = location_type
    access.location.id = location_id
    access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    return access


def _unmap(address: int, size: int, ranges: list[tuple[int, int]]) -> None:
    for offset, length in ranges:
        cu.cuMemUnmap(address + offset, length)
    cu.cuMemAddressFree(address, size)


@cache
def _probe_handle_type(handle_type) -> tuple[bool, str]:
    """Probe whether host-NUMA cuMem supports creating and exporting `handle_type`."""
    try:
        prop = _host_allocation_prop(_gpu_numa_node(), handle_type)
        handle = _call_driver(cu.cuMemCreate, _allocation_granularity(prop), prop, 0)
        try:
            if handle_type == FABRIC_HANDLE:
                _export_fabric_handle(handle)
            else:
                fd = _export_posix_fd(handle)
                os.close(fd)
        finally:
            cu.cuMemRelease(handle)
    except Exception as exc:
        return False, str(exc)
    return True, ""


def host_memory_handle_type():
    """Return the supported host-NUMA cuMem shareable handle type, or None."""
    ok_fabric, err_fabric = _probe_handle_type(FABRIC_HANDLE)
    if ok_fabric:
        return FABRIC_HANDLE
    if _posix_fd_enabled():
        ok_fd, err_fd = _probe_handle_type(POSIX_FD_HANDLE)
        if ok_fd:
            logger.info_once(
                "Host-NUMA cuMem FABRIC handles are unavailable (%s); using "
                "POSIX_FD 2 MiB GPU-page sharing for Engram host tables.",
                err_fabric,
            )
            return POSIX_FD_HANDLE
        reason = f"FABRIC: {err_fabric}; POSIX_FD: {err_fd}"
    else:
        reason = f"FABRIC: {err_fabric}; POSIX_FD disabled via env"
    logger.info_once(
        "Host-NUMA cuMem shareable handles are unavailable (%s); Engram DP "
        "replicas share tables through /dev/shm.",
        reason,
    )
    return None


def fabric_host_memory_supported() -> bool:
    """Whether host-NUMA cuMem sharing (FABRIC or POSIX_FD) is supported here."""
    return host_memory_handle_type() is not None


def _send_fds(server: socket.socket, num_peers: int, fds: list[int]) -> None:
    for _ in range(num_peers):
        connection, _ = server.accept()
        with connection:
            connection.settimeout(SOCKET_TIMEOUT_S)
            for i in range(0, len(fds), FD_BATCH_SIZE):
                batch = fds[i : i + FD_BATCH_SIZE]
                socket.send_fds(connection, [b"\0"], batch)
            # Wait for peer ACK so socket/dir teardown cannot race FD receipt.
            connection.recv(1)


def _receive_fds(path: str, count: int) -> list[int]:
    fds: list[int] = []
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(SOCKET_TIMEOUT_S)
        connection.connect(path)
        try:
            while len(fds) < count:
                want = min(FD_BATCH_SIZE, count - len(fds))
                _, received, _, _ = socket.recv_fds(connection, 1, want)
                if not received:
                    raise ConnectionError("Engram rank 0 closed the FD socket")
                fds.extend(received)
            connection.sendall(b"\1")
        except BaseException:
            _close(fds)
            raise
    return fds


def _gather_group_numa_nodes(
    group: GroupCoordinator, local_numa: int | None = None
) -> list[int]:
    """Collect each rank's host NUMA node across `group`."""
    node = _gpu_numa_node() if local_numa is None else int(local_numa)
    if group.world_size <= 1:
        return [node]
    gathered: list[int | None] = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, node, group=group.cpu_group)
    return [int(n) if n is not None and n >= 0 else node for n in gathered]


def _group_numa_nodes(group: GroupCoordinator) -> tuple[int, ...]:
    """Collect sorted unique host NUMA nodes across all ranks in the group."""
    rank_numas = _gather_group_numa_nodes(group)
    unique = sorted(set(rank_numas))
    return tuple(unique) if unique else (rank_numas[0],)


def _create_table(
    num_bytes: int,
    handle_type,
    *,
    numa_nodes: tuple[int, ...],
    need_peer_export: bool,
) -> tuple[list, list[int], list[bytes], int, int]:
    """Allocate and export a host table striped across `numa_nodes`.

    Single-NUMA groups (e.g. EP4 within one socket) place 100% of chunks on
    their local NUMA node (0% cross-NUMA). Multi-NUMA groups (e.g. node-wide
    DP8 spanning two sockets) stripe 2 GiB chunks evenly across all covered
    NUMA nodes to balance memory headroom and aggregate DRAM bandwidth.

    Stops once any target node would drop below its reserve. The kernel compacts
    to find 2M pages and fails the chunk, rather than OOM-killing, if it cannot.
    """
    props = {node: _host_allocation_prop(node, handle_type) for node in numa_nodes}
    granularity = max(_allocation_granularity(p) for p in props.values())
    padded_bytes = round_up(num_bytes, granularity)
    reserves = {
        node: get_memory_node_info(node).total_memory * NUMA_RESERVE_FRACTION
        for node in numa_nodes
    }
    handles: list = []
    fds: list[int] = []
    fabric_handles: list[bytes] = []
    try:
        for idx, (offset, length) in enumerate(_chunk_ranges(padded_bytes)):
            node = numa_nodes[idx % len(numa_nodes)]
            handles.append(_call_driver(cu.cuMemCreate, length, props[node], 0))
            if get_memory_node_info(node).available_memory < reserves[node]:
                raise MemoryError(
                    f"NUMA node {node} fell below its "
                    f"{reserves[node] / 2**30:.1f} GiB reserve after "
                    f"{(offset + length) / 2**30:.1f} of "
                    f"{padded_bytes / 2**30:.1f} GiB"
                )
        if need_peer_export:
            if handle_type == FABRIC_HANDLE:
                fabric_handles = [_export_fabric_handle(h) for h in handles]
            else:
                fds = [_export_posix_fd(h) for h in handles]
    except BaseException:
        _close(fds)
        _release(handles)
        raise
    return handles, fds, fabric_handles, padded_bytes, granularity


def _map_table(
    table: ExportedHostTable, num_bytes: int, handles: list, fds: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map a host table, importing handles/FDs unless given, and release them.

    Returns CPU and GPU uint8 views; either keeps the mapping alive.
    """
    device = torch.accelerator.current_device_index()
    address = None
    mapped: list[tuple[int, int]] = []
    try:
        if not handles:
            if table.handle_kind == "fabric":
                for exported in table.fabric_handles:
                    handles.append(
                        _call_driver(
                            cu.cuMemImportFromShareableHandle, exported, FABRIC_HANDLE
                        )
                    )
            else:
                for fd in fds:
                    handles.append(
                        _call_driver(
                            cu.cuMemImportFromShareableHandle, fd, POSIX_FD_HANDLE
                        )
                    )
        address = int(
            _call_driver(
                cu.cuMemAddressReserve, table.padded_bytes, table.granularity, 0, 0
            )
        )
        for (offset, length), handle in zip(_chunk_ranges(table.padded_bytes), handles):
            _call_driver(cu.cuMemMap, address + offset, length, 0, handle, 0)
            mapped.append((offset, length))
        location = cu.CUmemLocationType
        access = [
            _read_write_access(location.CU_MEM_LOCATION_TYPE_DEVICE, device),
            *(
                _read_write_access(location.CU_MEM_LOCATION_TYPE_HOST_NUMA, node)
                for node in table.numa_nodes
            ),
        ]
        _call_driver(
            cu.cuMemSetAccess, address, table.padded_bytes, access, len(access)
        )
    except BaseException:
        if address is not None:
            _unmap(address, table.padded_bytes, mapped)
        raise
    finally:
        # The mappings keep the allocations alive.
        _release(handles)
        handles.clear()

    host_buffer = (ctypes.c_uint8 * num_bytes).from_address(address)
    finalizer = weakref.finalize(
        host_buffer, _unmap, address, table.padded_bytes, mapped
    )
    finalizer.atexit = False  # type: ignore[misc]
    gpu_view = _gpu_view(address, num_bytes, owner=host_buffer)
    return torch.frombuffer(host_buffer, dtype=torch.uint8), gpu_view


def _gpu_view(address: int, num_bytes: int, owner: object = None) -> torch.Tensor:
    """A uint8 tensor over mapped memory; torch retains `owner` with it."""
    # Name the device: an index-less "cuda" makes torch copy the memory.
    return torch.as_tensor(
        SimpleNamespace(
            __cuda_array_interface__={
                "shape": (num_bytes,),
                "typestr": "|u1",
                "data": (address, False),
                "version": 3,
            },
            owner=owner,
        ),
        device=torch.device("cuda", torch.accelerator.current_device_index()),
    )


def share_host_table(
    num_bytes: int,
    group: GroupCoordinator,
    *,
    per_numa: bool = False,
    local_numa: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Map one host-NUMA cuMem table on every rank of a node-local group, or
    None on all of them.

    When `per_numa=False` (or all ranks share one NUMA node), rank 0 creates
    one table striped across the group's NUMA nodes and shares its handles
    (FABRIC broadcast or POSIX_FD over a Unix domain socket).

    When `per_numa=True` and the group spans multiple NUMA nodes, each host
    NUMA node's leader rank creates one full 100%-local 2 MiB cuMem copy and
    shares its handles only with peers on the same NUMA node, giving both
    2 MiB GPU huge pages and 0% cross-socket xGMI/UPI Engram reads.
    """
    handles: list = []
    fds: list[int] = []
    local_table: ExportedHostTable | None = None
    table: ExportedHostTable | None = None
    error: str | None = None
    server: socket.socket | None = None
    directory: str | None = None
    enabled = (
        host_memory_handle_type() is not None if group.rank_in_group == 0 else False
    )
    if not group.broadcast_object(enabled):
        return None
    rank_numas: list[int] = []
    unique_numas: tuple[int, ...] = ()
    try:
        rank_numas = _gather_group_numa_nodes(group, local_numa=local_numa)
        unique_numas = tuple(sorted(set(rank_numas)))
    except Exception as exc:
        error = describe_error(exc)

    use_per_numa = per_numa and len(unique_numas) > 1
    if error is None:
        if use_per_numa:
            my_numa = rank_numas[group.rank_in_group]
            members = [r for r, n in enumerate(rank_numas) if n == my_numa]
            leader_rank = members[0]
            is_leader = group.rank_in_group == leader_rank
            target_numas: tuple[int, ...] = (my_numa,)
            num_peers = len(members) - 1
            sock_name = f"fds_numa{my_numa}"
        else:
            leader_rank = 0
            is_leader = group.rank_in_group == 0
            target_numas = unique_numas
            num_peers = group.world_size - 1
            sock_name = "fds"
    else:
        leader_rank = 0
        is_leader = False
        target_numas = ()
        num_peers = 0
        sock_name = "fds"

    if (
        is_leader
        and error is None
        and (handle_type := host_memory_handle_type()) is not None
    ):
        try:
            need_peers = num_peers > 0
            (
                handles,
                fds,
                fabric_handles,
                padded_bytes,
                granularity,
            ) = _create_table(
                num_bytes,
                handle_type,
                numa_nodes=target_numas,
                need_peer_export=need_peers,
            )
            socket_path = ""
            if handle_type == POSIX_FD_HANDLE and need_peers:
                directory = tempfile.mkdtemp(prefix="vllm_engram_", dir=SHM_PATH)
                server = socket.socket(socket.AF_UNIX)
                server.settimeout(SOCKET_TIMEOUT_S)
                socket_path = os.path.join(directory, sock_name)
                server.bind(socket_path)
                server.listen(num_peers + 1)
            local_table = ExportedHostTable(
                numa_nodes=target_numas,
                padded_bytes=padded_bytes,
                granularity=granularity,
                handle_kind="fabric" if handle_type == FABRIC_HANDLE else "posix_fd",
                fabric_handles=fabric_handles,
                socket_path=socket_path,
            )
        except Exception as exc:
            error = describe_error(exc)

    if use_per_numa:
        gathered_tables: list[tuple[ExportedHostTable | None, str | None]] = [
            (None, None)
        ] * group.world_size
        torch.distributed.all_gather_object(
            gathered_tables, (local_table, error), group=group.cpu_group
        )
        create_errors = [
            f"EDP rank {r}: {err}" for r, (_, err) in enumerate(gathered_tables) if err
        ]
        if create_errors:
            error = "; ".join(create_errors)
            table = None
        else:
            table = gathered_tables[leader_rank][0]
            if table is None:
                error = (
                    f"NUMA leader rank {leader_rank} did not export a cuMem host table"
                )
    else:
        table, error = group.broadcast_object((local_table, error))

    views = None
    try:
        if table is not None:
            if table.handle_kind == "posix_fd" and table.socket_path:
                if server is not None:
                    _send_fds(server, num_peers, fds)
                else:
                    count = len(_chunk_ranges(table.padded_bytes))
                    fds = _receive_fds(table.socket_path, count)
            views = _map_table(table, num_bytes, handles, fds)
    except Exception as exc:
        error = describe_error(exc)
    finally:
        _close(fds)
        _release(handles)
        if server is not None:
            server.close()
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
    if table is not None:
        if not (error := gather_errors(group, error)):
            if group.rank_in_group == 0:
                if use_per_numa:
                    logger.info(
                        "Engram host table mapped via cuMem (%s, per-NUMA): "
                        "%.2f GiB x %d NUMA nodes %s (%d KiB GPU pages, "
                        "%d chunks/node)",
                        table.handle_kind.upper(),
                        table.padded_bytes / 2**30,
                        len(unique_numas),
                        list(unique_numas),
                        table.granularity // 1024,
                        len(_chunk_ranges(table.padded_bytes)),
                    )
                else:
                    logger.info(
                        "Engram host table mapped via cuMem (%s): %.2f GiB on NUMA %s "
                        "(%d KiB GPU pages, %d chunks)",
                        table.handle_kind.upper(),
                        table.padded_bytes / 2**30,
                        list(table.numa_nodes),
                        table.granularity // 1024,
                        len(_chunk_ranges(table.padded_bytes)),
                    )
            return views
        views = None
    if error and group.rank_in_group == 0:
        logger.warning(
            "Engram host table cannot use host-NUMA cuMem (%s); falling back "
            "to /dev/shm, whose 64K GPU pages make lookups slower.",
            error,
        )
    return None
