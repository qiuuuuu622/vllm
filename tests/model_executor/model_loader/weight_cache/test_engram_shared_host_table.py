# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight cache daemons serve one DP-shared Engram host table per node.

Co-located daemon ranks build a DeepSeek V4.1 Engram table the way engines do
with `dp_shared_memory`: one file that every rank maps and the group leader
loads. Capturing the daemon state adopts that file instead of copying the
table per rank, and each engine rank maps it read-only from the descriptor its
daemon sends. Without `dp_shared_memory`, co-located ranks split the table's
heads instead, and each rank's shard is copied into its own memfd.
"""

import gc
import logging
import os
import socket
from contextlib import ExitStack, suppress
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed import parallel_state
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.model_executor.model_loader.utils import _register_processed_tensors
from vllm.model_executor.utils import weights_already_processed
from vllm.models.deepseek_v41.common import engram as engram_mod
from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding
from vllm.preload.daemon import WeightCacheDaemon
from vllm.preload.ipc_backends import memfd_storage
from vllm.preload.ipc_backends.base import rebuild_entries, record_bytes
from vllm.preload.ipc_backends.memfd_storage import (
    MemfdStorageEntry,
    SharedHostFileEntry,
)
from vllm.preload.ipc_backends.serial_utils import (
    SharedFileDescriptor,
    recv_msg,
    send_msg,
)
from vllm.preload.ipc_backends.torch_ipc import TorchIPCBackend
from vllm.preload.weight_seed.utils import rebuild_tensors
from vllm.utils import huge_page_mapping
from vllm.utils.huge_page_mapping import huge_page_bytes
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.cpu_test

WORLD_SIZE = 3
DIM, BLOCK = 64, 32
HEAD_SIZES = (97, 101, 103, 107, 109, 113)
ROWS = sum(HEAD_SIZES)
READ_ONLY = 0x08  # cudaHostRegisterReadOnly
NOT_SUPPORTED = 801  # cudaErrorNotSupported
HUGE_PAGE = 2 << 20


class _HostRegistry:
    """CPU stand-in for CUDA host registration that records every range."""

    def __init__(self, fail_read_only: bool = False):
        self.fail_read_only = fail_read_only
        self.registered: list[tuple[int, int]] = []
        self.unregistered: list[int] = []
        self.pending_error = 0
        self.events: list[str] = []

    def register(self, address: int, flags: int = 0) -> int:
        self.events.append(f"register:{flags:#x}")
        if self.fail_read_only and flags & READ_ONLY:
            self.pending_error = NOT_SUPPORTED
            return NOT_SUPPORTED
        self.registered.append((address, flags))
        return 0

    def unregister(self, address: int) -> int:
        self.unregistered.append(address)
        return 0

    def get_last_error(self) -> int:
        error, self.pending_error = self.pending_error, 0
        return error

    def cudart_library(self) -> SimpleNamespace:
        """`CudaRTLibrary()`, used by read-only shared host tables."""
        return SimpleNamespace(
            cudaHostRegister=lambda address, nbytes, flags: self.register(
                address, flags
            ),
            cudaHostUnregister=self.unregister,
            cudaGetLastError=self.get_last_error,
        )

    def torch_cudart(self) -> SimpleNamespace:
        """`torch.cuda.cudart()`, used by the Engram table allocators."""
        return SimpleNamespace(
            cudaHostRegister=lambda address, nbytes, flags: SimpleNamespace(
                value=self.register(address, flags)
            ),
            cudaHostUnregister=lambda address: SimpleNamespace(
                value=self.unregister(address)
            ),
        )

    def device_runtime(self) -> SimpleNamespace:
        """`get_device_runtime()`, used by private memfd tables."""
        return SimpleNamespace(
            register_host=lambda address, nbytes: self.register(address) == 0,
            unregister_host=self.unregister,
        )


def _patch_host_platform(patch: pytest.MonkeyPatch, registry: _HostRegistry) -> None:
    """Run the Engram table and weight cache paths without a GPU."""
    patch.setattr(torch.cuda, "cudart", registry.torch_cudart)
    patch.setattr(torch.Tensor, "is_pinned", lambda self, *args: True)
    patch.setattr(torch.UntypedStorage, "is_pinned", lambda self, *args: True)
    patch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=4),
    )
    patch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    patch.setattr(torch.accelerator, "empty_cache", lambda: None)
    patch.setattr(torch.accelerator, "empty_host_cache", lambda: None)
    patch.setattr(engram_mod, "is_uva_available", lambda: True)
    patch.setattr(engram_mod, "get_accelerator_view_from_cpu_tensor", lambda t: t)
    patch.setattr(engram_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    patch.setattr(engram_mod, "get_tensor_model_parallel_rank", lambda: 0)
    patch.setattr(memfd_storage, "CudaRTLibrary", registry.cudart_library)
    patch.setattr(memfd_storage, "get_device_runtime", registry.device_runtime)


def _offer(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 rows and E8M0 scale bytes a rank loads; ranks offer different ones."""
    generator = torch.Generator().manual_seed(rank)
    weight = torch.randint(0, 256, (ROWS, DIM), dtype=torch.uint8, generator=generator)
    scales = torch.randint(
        0, 256, (ROWS, DIM // BLOCK), dtype=torch.uint8, generator=generator
    )
    return weight, scales


def _build_table(dp_shared_memory: bool) -> ParallelEngramEmbedding:
    return ParallelEngramEmbedding(
        ROWS,
        DIM,
        HEAD_SIZES,
        block_size=BLOCK,
        cpu_offload=True,
        dp_shared_memory=dp_shared_memory,
        use_thp=True,
    )


def _mappings(stat: os.stat_result) -> list[str]:
    """This process's mappings of a file."""
    device = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}"
    with open("/proc/self/maps") as maps:
        return [
            line for line in maps if line.split()[3:5] == [device, str(stat.st_ino)]
        ]


def _mapping_at(address: int) -> list[str]:
    """Fields of the mapping containing an address."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            start, end = (int(bound, 16) for bound in fields[0].split("-"))
            if start <= address < end:
                return fields
    raise AssertionError(f"No mapping contains {address:#x}")


def _weight_cache_memfds() -> set[int]:
    """Inodes of the weight cache memfds this process holds open."""
    inodes = set()
    for fd in os.listdir("/proc/self/fd"):
        # The descriptor listing the directory is gone by now.
        with suppress(FileNotFoundError):
            if "memfd:vllm_weight_cache" in os.readlink(f"/proc/self/fd/{fd}"):
                inodes.add(os.stat(f"/proc/self/fd/{fd}").st_ino)
    return inodes


def _engine_load(
    daemon: WeightCacheDaemon, dp_shared_memory: bool
) -> ParallelEngramEmbedding:
    """Map the daemon's state like `IpcWeightCacheLoader` does."""
    storages, manifest, aliases, _ = daemon._export_state()
    sender, receiver = socket.socketpair()
    with sender, receiver:
        # Descriptors cross the socket as in the daemon protocol.
        send_msg(sender, {"storages": storages})
        response = recv_msg(receiver)
    records = rebuild_entries(response["storages"], device_index=0)
    buffers = [
        record_bytes(record, storage["nbytes"])
        for record, storage in zip(records, manifest["storages"], strict=True)
    ]
    with torch.device("meta"):
        table = _build_table(dp_shared_memory)
    tensors = rebuild_tensors(manifest, buffers)
    _register_processed_tensors(table, tensors, manifest, aliases)
    with weights_already_processed():
        table.process_weights_after_loading()
    return table


def _rank_worker(rank: int, port: int, shm_dir: str, dp_shared_memory: bool) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    registry = _HostRegistry()
    with ExitStack() as stack:
        patch = stack.enter_context(pytest.MonkeyPatch.context())
        _patch_host_platform(patch, registry)
        patch.setattr(engram_mod, "SHM_PATH", shm_dir)
        # The node-local Engram DP group of co-located daemon ranks.
        group = GroupCoordinator(
            group_ranks=[list(range(WORLD_SIZE))],
            local_rank=0,
            torch_distributed_backend="gloo",
            use_device_communicator=False,
            group_name="edp",
        )
        patch.setattr(parallel_state, "_ENGRAM_DP", group)

        # Daemon: build and load the table, then capture its state.
        table = _build_table(dp_shared_memory)
        start, rows = table.vocab_start_idx, table.part_num_embeddings
        weight, scales = _offer(rank)
        for param, loaded in (
            (table.weight, weight.view(torch.float8_e4m3fn)),
            (table.weight_scale_inv, scales),
        ):
            cast(Any, param).weight_loader(param, loaded)
        daemon = object.__new__(WeightCacheDaemon)
        daemon.backend = TorchIPCBackend()
        daemon.model = table
        daemon.vllm_config = cast(
            Any,
            SimpleNamespace(
                compilation_config=SimpleNamespace(static_forward_context={})
            ),
        )
        del table, param
        daemon.capture_state()
        assert daemon.state is not None
        (record,) = daemon.state.storages
        owner = record.owner
        assert isinstance(owner, MemfdStorageEntry)
        assert isinstance(owner, SharedHostFileEntry) == dp_shared_memory
        stat = os.fstat(owner.fd.fileno())
        assert stat.st_size == rows * (DIM + DIM // BLOCK)
        if dp_shared_memory:
            # The daemon adopts the shared file: no copy, no mapping, no path.
            assert not _weight_cache_memfds() and not _mappings(stat)
            assert stat.st_nlink == 0 and not os.listdir(shm_dir)
        else:
            # Its shard's memfd copy stays mapped in the daemon.
            assert _weight_cache_memfds() == {stat.st_ino}
            assert len(_mappings(stat)) == 1
        daemon_mappings = len(_mappings(stat))
        # The leader's rows of every head when shared, else this rank's heads.
        weight, scales = _offer(0 if dp_shared_memory else rank)
        expected = weight[start : start + rows], scales[start : start + rows]

        # Engine: map the table and read the loaded rows back, twice, since a
        # restarted engine maps the same table again.
        for _ in range(2):
            engine = _engine_load(daemon, dp_shared_memory)
            assert engine.weight.dtype == torch.float8_e4m3fn
            assert torch.equal(engine.weight.view(torch.uint8), expected[0])
            assert torch.equal(engine.weight_scale_inv, expected[1])
            fields = _mapping_at(engine.weight.data_ptr())
            assert int(fields[4]) == stat.st_ino
            if dp_shared_memory:
                assert engine.weight.data_ptr() % huge_page_bytes() == 0
            assert fields[1] == ("r--s" if dp_shared_memory else "rw-s")
            # Both parameters are views of the one mapping of the table.
            assert _mapping_at(engine.weight_scale_inv.data_ptr()) == fields
            assert len(_mappings(stat)) == daemon_mappings + 1
            del engine
            gc.collect()
            assert len(_mappings(stat)) == daemon_mappings
        if dp_shared_memory:
            assert registry.registered[-1][1] == READ_ONLY

        # One allocation of the whole table per node, or one shard per rank.
        tables: list[Any] = [None] * WORLD_SIZE
        dist.all_gather_object(tables, (stat.st_dev, stat.st_ino, start, rows))
        if dp_shared_memory:
            assert tables == [tables[0]] * WORLD_SIZE and rows == ROWS
        else:
            assert len({table[:2] for table in tables}) == WORLD_SIZE
            assert sum(table[3] for table in tables) == ROWS

        # A running engine keeps serving after its daemon exits.
        engine = _engine_load(daemon, dp_shared_memory)
        owner.fd.close()
        daemon.state = None
        del record, owner
        gc.collect()
        assert torch.equal(engine.weight.view(torch.uint8), expected[0])
        del engine
        gc.collect()
        assert not _mappings(stat)
        assert sorted(registry.unregistered) == sorted(
            address for address, _ in registry.registered
        )
    dist.destroy_process_group()


@pytest.mark.parametrize("dp_shared_memory", [True, False], ids=["shared", "sharded"])
def test_daemon_serves_one_engram_table_per_node(tmp_path, dp_shared_memory):
    mp.spawn(
        _rank_worker,
        args=(get_open_port(), str(tmp_path), dp_shared_memory),
        nprocs=WORLD_SIZE,
        join=True,
    )


@pytest.mark.parametrize("read_only_supported", [True, False])
def test_shared_host_file_maps_read_only(monkeypatch, caplog_vllm, read_only_supported):
    """Engines map shared tables read-only, or writable where the device cannot
    register read-only host memory, on a huge page boundary and without
    collapsing pages their siblings pin; the log reports what huge pages back."""
    nbytes = 3 * 4096 + 100
    content = torch.randint(0, 256, (nbytes,), dtype=torch.uint8)
    fd = os.memfd_create("vllm_test_table", os.MFD_CLOEXEC)
    os.write(fd, content.numpy().tobytes())
    entry = SharedHostFileEntry(SharedFileDescriptor(fd), nbytes)

    registry = _HostRegistry(fail_read_only=not read_only_supported)
    events = registry.events
    monkeypatch.setattr(memfd_storage, "CudaRTLibrary", registry.cudart_library)
    monkeypatch.setattr(memfd_storage, "get_device_runtime", registry.device_runtime)
    monkeypatch.setattr(
        memfd_storage, "_advise_huge_pages", lambda mapping, n: events.append("advise")
    )
    monkeypatch.setattr(
        memfd_storage,
        "_collapse_mapping_huge_pages",
        lambda address, n: events.append("collapse"),
    )
    monkeypatch.setattr(huge_page_mapping, "huge_page_bytes", lambda: HUGE_PAGE)
    # What the kernel reports as PMD-mapped once registration faulted it in.
    huge_bytes = nbytes // 4 if read_only_supported else 0
    monkeypatch.setattr(memfd_storage, "huge_page_mapped_bytes", lambda _: huge_bytes)

    with caplog_vllm.at_level(logging.INFO, logger=memfd_storage.__name__):
        record = entry.rebuild(device_index=0)
    table = torch.empty(0, dtype=torch.uint8).set_(record.storage)
    assert torch.equal(table, content)
    assert table.data_ptr() % HUGE_PAGE == 0
    coverage = f"huge pages back {100 * huge_bytes / nbytes:.0f}%"
    assert any(coverage in r.getMessage() for r in caplog_vllm.records)
    perms = _mapping_at(table.data_ptr())[1]
    if read_only_supported:
        assert events == ["register:0x8"]
        assert perms == "r--s"
    else:
        # The failed attempt's error is drained before the writable mapping.
        assert events == ["register:0x8", "register:0x0"]
        assert registry.pending_error == 0
        assert perms == "rw-s"
    del record, table
    gc.collect()
    assert registry.unregistered == [address for address, _ in registry.registered]
