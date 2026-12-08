# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for MemfdStorageEntry THP and MooncakeMover multi-rail RoCE."""

from __future__ import annotations

import mmap
import sys
from pathlib import Path

import torch

from vllm.model_executor.model_loader.weight_cache.ipc_backends import (
    memfd_storage as memfd_mod,
)
from vllm.model_executor.model_loader.weight_cache.ipc_backends.memfd_storage import (
    MemfdStorageEntry,
)
from vllm.model_executor.model_loader.weight_cache.weight_seed import (
    mooncake as mooncake_mod,
)
from vllm.model_executor.model_loader.weight_cache.weight_seed.core import get_mover
from vllm.model_executor.model_loader.weight_cache.weight_seed.mooncake import (
    MooncakeMover,
    resolve_mooncake_rdma_endpoint,
)
from vllm.model_executor.model_loader.weight_cache.weight_seed.utils import (
    allocate_storage,
    build_manifest,
)


def test_memfd_thp_applies_madvise_and_collapses_before_host_register(
    monkeypatch,
) -> None:
    events: list[tuple[str, int]] = []
    real_mmap = mmap.mmap

    class _RecordingMmap:
        def __init__(self, fd: int, length: int):
            self._inner = real_mmap(fd, length)

        def madvise(self, option: int, *args):
            events.append(("madvise", option))
            return self._inner.madvise(option, *args)

        def __buffer__(self, flags):
            return memoryview(self._inner)

        def close(self):
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def record_collapse(addr: int, nbytes: int) -> tuple[int, int]:
        events.append(("collapse", nbytes))
        return nbytes, nbytes

    def record_host_register(addr: int, nbytes: int) -> bool:
        events.append(("host_register", nbytes))
        return True

    monkeypatch.setattr(memfd_mod, "_THP_MIN_BYTES", 4096)
    monkeypatch.setattr(memfd_mod, "huge_page_bytes", lambda: 2 << 20)
    monkeypatch.setattr(memfd_mod, "collapse_huge_pages", record_collapse)
    monkeypatch.setattr(memfd_mod, "host_register", record_host_register)
    monkeypatch.setattr(memfd_mod, "host_unregister", lambda addr: None)

    # Large table (>= threshold): from_storage advises and collapses.
    src = torch.arange(8192, dtype=torch.uint8)
    monkeypatch.setattr(memfd_mod.mmap, "mmap", _RecordingMmap)
    record = MemfdStorageEntry.from_storage(src.untyped_storage())
    assert isinstance(record.owner, MemfdStorageEntry)
    assert ("madvise", mmap.MADV_HUGEPAGE) in events
    assert ("collapse", 8192) in events
    assert events.index(("madvise", mmap.MADV_HUGEPAGE)) < events.index(
        ("collapse", 8192)
    )

    # Consumer rebuild: madvise -> collapse -> host_register (strictly ordered).
    events.clear()
    rebuilt = record.owner.rebuild(device_index=0)
    assert events == [
        ("madvise", mmap.MADV_HUGEPAGE),
        ("collapse", 8192),
        ("host_register", 8192),
    ]
    out = torch.empty(0, dtype=torch.uint8).set_(rebuilt.storage)
    assert torch.equal(out, src)
    del rebuilt, out, record


def test_memfd_thp_skips_small_tables_and_degrades_gracefully(monkeypatch) -> None:
    collapse_calls = 0

    def counting_collapse(addr: int, nbytes: int):
        nonlocal collapse_calls
        collapse_calls += 1
        return nbytes, nbytes

    monkeypatch.setattr(memfd_mod, "_THP_MIN_BYTES", 64 << 20)
    monkeypatch.setattr(memfd_mod, "huge_page_bytes", lambda: 2 << 20)
    monkeypatch.setattr(memfd_mod, "collapse_huge_pages", counting_collapse)
    monkeypatch.setattr(memfd_mod, "host_register", lambda addr, nbytes: True)
    monkeypatch.setattr(memfd_mod, "host_unregister", lambda addr: None)

    # Small buffer (< 64 MiB): skipped.
    small = torch.arange(1024, dtype=torch.uint8)
    record = MemfdStorageEntry.from_storage(small.untyped_storage())
    assert isinstance(record.owner, MemfdStorageEntry)
    rebuilt = record.owner.rebuild(device_index=0)
    assert collapse_calls == 0
    del rebuilt, record

    # Kernel without THP (huge_page_bytes == PAGESIZE): skipped safely.
    monkeypatch.setattr(memfd_mod, "_THP_MIN_BYTES", 512)
    monkeypatch.setattr(memfd_mod, "huge_page_bytes", lambda: mmap.PAGESIZE)
    record = MemfdStorageEntry.from_storage(small.untyped_storage())
    assert isinstance(record.owner, MemfdStorageEntry)
    rebuilt = record.owner.rebuild(device_index=0)
    assert collapse_calls == 0
    del rebuilt, record

    # Non-Linux platform: skipped safely.
    monkeypatch.setattr(memfd_mod, "huge_page_bytes", lambda: 2 << 20)
    monkeypatch.setattr(memfd_mod.sys, "platform", "darwin")
    record = MemfdStorageEntry.from_storage(small.untyped_storage())
    assert isinstance(record.owner, MemfdStorageEntry)
    rebuilt = record.owner.rebuild(device_index=0)
    assert collapse_calls == 0
    del rebuilt, record

    # OSError from collapse_huge_pages degrades without failing rebuild.
    monkeypatch.setattr(memfd_mod.sys, "platform", sys.platform)

    def failing_collapse(addr: int, nbytes: int):
        raise OSError("MADV_COLLAPSE unsupported")

    monkeypatch.setattr(memfd_mod, "collapse_huge_pages", failing_collapse)
    record = MemfdStorageEntry.from_storage(small.untyped_storage())
    assert isinstance(record.owner, MemfdStorageEntry)
    rebuilt = record.owner.rebuild(device_index=0)
    out = torch.empty(0, dtype=torch.uint8).set_(rebuilt.storage)
    assert torch.equal(out, small)
    del rebuilt, out, record


def test_build_manifest_records_pinned_cpu_storage(monkeypatch) -> None:
    pinned_tensor = torch.zeros(128, dtype=torch.uint8)
    plain_tensor = torch.zeros(64, dtype=torch.uint8)
    pinned_ptr = pinned_tensor.untyped_storage().data_ptr()

    monkeypatch.setattr(
        torch.UntypedStorage,
        "is_pinned",
        lambda self: self.data_ptr() == pinned_ptr,
    )

    manifest, _ = build_manifest(
        {"engram": pinned_tensor, "meta": plain_tensor},
        {"engram": "param", "meta": "buffer"},
    )
    engram_idx = manifest["tensors"]["engram"]["storage"]
    meta_idx = manifest["tensors"]["meta"]["storage"]
    assert manifest["storages"][engram_idx].get("pinned") is True
    assert "pinned" not in manifest["storages"][meta_idx]

    # On non-CUDA hosts, allocate_storage safely allocates unpinned CPU tensor.
    buf = allocate_storage(manifest["storages"][engram_idx], torch.device("cpu"))
    assert buf.device.type == "cpu"
    assert buf.nbytes == 128


def _clear_rdma_envs(monkeypatch) -> None:
    for key in (
        "VLLM_WEIGHT_CACHE_RDMA_HOST",
        "VLLM_WEIGHT_CACHE_RDMA_DEVICE",
        "VLLM_WEIGHT_CACHE_RDMA_PROTOCOL",
        "VLLM_GPU_NIC_PCIE_MAPPING",
        "UCX_NET_DEVICES",
        "NCCL_IB_HCA",
    ):
        monkeypatch.delenv(key, raising=False)


def test_mooncake_rdma_endpoint_defaults_backward_compatible(monkeypatch) -> None:
    _clear_rdma_envs(monkeypatch)
    monkeypatch.setattr(mooncake_mod, "get_ip", lambda: "192.168.1.50")

    host, dev = resolve_mooncake_rdma_endpoint(device_index=0)
    assert (host, dev) == ("192.168.1.50", "")


def test_mooncake_rdma_endpoint_explicit_env_overrides(monkeypatch) -> None:
    _clear_rdma_envs(monkeypatch)
    monkeypatch.setattr(
        mooncake_mod.current_platform,
        "device_id_to_physical_device_id",
        lambda idx: idx,
    )

    # Single host + single device (strips port suffix).
    monkeypatch.setenv("VLLM_WEIGHT_CACHE_RDMA_HOST", "10.200.2.15")
    monkeypatch.setenv("VLLM_WEIGHT_CACHE_RDMA_DEVICE", "mlx5_2:1")
    assert resolve_mooncake_rdma_endpoint(device_index=2) == ("10.200.2.15", "mlx5_2")

    # Per-GPU list for host (comma-separated) and device (semicolon-separated).
    monkeypatch.setenv(
        "VLLM_WEIGHT_CACHE_RDMA_HOST", "10.200.0.15,10.200.1.15,10.200.2.15"
    )
    monkeypatch.setenv("VLLM_WEIGHT_CACHE_RDMA_DEVICE", "mlx5_0;mlx5_1,mlx5_2;mlx5_3:1")
    assert resolve_mooncake_rdma_endpoint(device_index=0) == ("10.200.0.15", "mlx5_0")
    assert resolve_mooncake_rdma_endpoint(device_index=1) == (
        "10.200.1.15",
        "mlx5_1,mlx5_2",
    )
    assert resolve_mooncake_rdma_endpoint(device_index=2) == ("10.200.2.15", "mlx5_3")

    # Explicit gpu=value mapping.
    monkeypatch.setenv("VLLM_WEIGHT_CACHE_RDMA_HOST", "0=10.200.0.20,3=10.200.3.20")
    monkeypatch.setenv("VLLM_WEIGHT_CACHE_RDMA_DEVICE", "0=mlx5_0,3=mlx5_6")
    assert resolve_mooncake_rdma_endpoint(device_index=3) == ("10.200.3.20", "mlx5_6")


def test_mooncake_rdma_endpoint_pcie_mapping_and_sysfs_ip(
    monkeypatch, tmp_path: Path
) -> None:
    _clear_rdma_envs(monkeypatch)
    monkeypatch.setenv(
        "VLLM_GPU_NIC_PCIE_MAPPING",
        "0000:1a:00.0=0000:1b:00.0,0000:3a:00.0=0000:3b:00.0",
    )
    monkeypatch.setattr(
        mooncake_mod.current_platform,
        "get_all_gpu_pci_bus_ids",
        lambda: {0: "0000:1a:00.0", 1: "0000:3a:00.0"},
    )
    monkeypatch.setattr(
        mooncake_mod.current_platform,
        "device_id_to_physical_device_id",
        lambda idx: idx,
    )

    import vllm.v1.executor.vllm_net_devices as net_dev_mod

    pci_to_rdma = {
        (0, 0x1B, 0, 0): "mlx5_0",
        (0, 0x3B, 0, 0): "mlx5_2",
    }
    monkeypatch.setattr(
        net_dev_mod, "rdma_name_for_nic_pci", lambda pci: pci_to_rdma[pci]
    )

    # Build fake sysfs /sys/class/infiniband/<dev>/device/net/<iface>
    (tmp_path / "mlx5_0" / "device" / "net" / "roce0").mkdir(parents=True)
    (tmp_path / "mlx5_2" / "device" / "net" / "roce2").mkdir(parents=True)
    monkeypatch.setattr(mooncake_mod, "_INFINIBAND_SYSFS", tmp_path)
    iface_ips = {"roce0": "10.200.0.11", "roce2": "10.200.2.11"}
    monkeypatch.setattr(
        mooncake_mod, "_get_interface_ipv4", lambda ifname: iface_ips.get(ifname)
    )

    assert resolve_mooncake_rdma_endpoint(device_index=0) == ("10.200.0.11", "mlx5_0")
    assert resolve_mooncake_rdma_endpoint(device_index=1) == ("10.200.2.11", "mlx5_2")


def test_mooncake_rdma_endpoint_ucx_and_nccl_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    _clear_rdma_envs(monkeypatch)
    monkeypatch.setattr(mooncake_mod, "get_ip", lambda: "192.168.1.99")
    (tmp_path / "mlx5_4" / "device" / "net" / "eth4").mkdir(parents=True)
    monkeypatch.setattr(mooncake_mod, "_INFINIBAND_SYSFS", tmp_path)
    monkeypatch.setattr(
        mooncake_mod,
        "_get_interface_ipv4",
        lambda ifname: "10.200.4.7" if ifname == "eth4" else None,
    )

    # UCX_NET_DEVICES with port suffix and negated entry.
    monkeypatch.setenv("UCX_NET_DEVICES", "^mlx5_bond_0,mlx5_4:1")
    assert resolve_mooncake_rdma_endpoint(device_index=4) == ("10.200.4.7", "mlx5_4")

    # UCX_NET_DEVICES="all" falls through to NCCL_IB_HCA.
    monkeypatch.setenv("UCX_NET_DEVICES", "all")
    monkeypatch.setenv("NCCL_IB_HCA", "=mlx5_4:1,^mlx5_bond_0")
    assert resolve_mooncake_rdma_endpoint(device_index=4) == ("10.200.4.7", "mlx5_4")

    # Missing sysfs netdev falls back to get_ip() while preserving RDMA device.
    monkeypatch.setenv("NCCL_IB_HCA", "mlx5_7:1")
    assert resolve_mooncake_rdma_endpoint(device_index=7) == ("192.168.1.99", "mlx5_7")


def test_mooncake_mover_passes_resolved_host_protocol_and_device(monkeypatch) -> None:
    _clear_rdma_envs(monkeypatch)
    monkeypatch.setenv("VLLM_WEIGHT_CACHE_RDMA_HOST", "10.200.5.33")
    monkeypatch.setenv("VLLM_WEIGHT_CACHE_RDMA_DEVICE", "mlx5_5")
    monkeypatch.setenv("VLLM_WEIGHT_CACHE_RDMA_PROTOCOL", "rdma")

    init_calls: list[tuple[str, str, str, str]] = []

    class _FakeEngine:
        def initialize(
            self, host: str, metadata: str, protocol: str, device: str
        ) -> int:
            init_calls.append((host, metadata, protocol, device))
            return 0

        def get_rpc_port(self) -> int:
            return 14567

    monkeypatch.setattr(mooncake_mod, "TransferEngine", _FakeEngine)

    mover = get_mover("mooncake", device_index=5)
    assert isinstance(mover, MooncakeMover)
    assert mover.device_index == 5

    engine, session = mover._initialize_engine()
    assert isinstance(engine, _FakeEngine)
    assert init_calls == [("10.200.5.33", "P2PHANDSHAKE", "rdma", "mlx5_5")]
    assert session == "10.200.5.33:14567"

    # IPv6 host is bracketed cleanly in session string.
    mover_v6 = MooncakeMover(
        protocol="tcp", device_name="mlx5_0", local_hostname="fd00::1"
    )
    _, session_v6 = mover_v6._initialize_engine()
    assert session_v6 == "[fd00::1]:14567"
    assert init_calls[-1] == ("fd00::1", "P2PHANDSHAKE", "tcp", "mlx5_0")
