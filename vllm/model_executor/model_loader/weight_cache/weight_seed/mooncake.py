# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mooncake weight mover: pull storages through the TransferEngine."""

import fcntl
import os
import socket
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_cache.weight_seed.core import (
    MOONCAKE_BACKEND,
    WeightMover,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import PlaceholderModule
from vllm.utils.network_utils import get_ip, join_host_port

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.weight_cache.ipc_backends.base import (
        StorageRecord,
    )

try:
    from mooncake.engine import TransferEngine
except ImportError:
    TransferEngine = PlaceholderModule("mooncake.engine").placeholder_attr(
        "TransferEngine"
    )

logger = init_logger(__name__)

# An unknown transfer state or failed unregistration must not turn into a
# use-after-free when the failed load drops its mover and destination tensors.
_retained_copies: list[tuple[object, list[torch.Tensor]]] = []

_SIOCGIFADDR = 0x8915
_INFINIBAND_SYSFS = Path("/sys/class/infiniband")


def _clean_rdma_device_token(token: str) -> str | None:
    """Normalize one RDMA device token from UCX/NCCL/explicit env vars."""
    item = token.strip()
    if not item or item.startswith("^"):
        return None
    if item.startswith("="):
        item = item[1:].strip()
    if ":" in item:
        item = item.split(":", 1)[0].strip()
    if not item or item.lower() in ("all", "lo"):
        return None
    return item


def _normalize_rdma_device_list(raw: str) -> str:
    """Parse a comma-separated RDMA device list, stripping port suffixes and
    negated entries while preserving order."""
    seen: set[str] = set()
    devices: list[str] = []
    for part in raw.split(","):
        cleaned = _clean_rdma_device_token(part)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            devices.append(cleaned)
    return ",".join(devices)


def _lookup_indexed_mapping(
    raw: str,
    gpu_indices: tuple[int, ...],
    *,
    allow_comma_list: bool,
    env_name: str,
) -> str:
    """Resolve an env var that may be a single value, `gpu=val` mapping, or
    per-GPU list."""
    value = raw.strip()
    if not value:
        return ""
    if "=" in value:
        sep = ";" if ";" in value else ","
        mapping: dict[int, str] = {}
        for segment in value.split(sep):
            segment = segment.strip()
            if not segment:
                continue
            if "=" not in segment:
                raise ValueError(
                    f"{env_name} contains malformed mapping entry {segment!r}; "
                    "expected '<gpu_index>=<value>'"
                )
            key_s, val_s = segment.split("=", 1)
            mapping[int(key_s.strip())] = val_s.strip()
        for idx in gpu_indices:
            if idx in mapping:
                return mapping[idx]
        raise ValueError(
            f"{env_name} has no entry for GPU index {gpu_indices}; "
            f"available keys: {sorted(mapping)}"
        )

    entries: list[str] | None = None
    if ";" in value:
        entries = [part.strip() for part in value.split(";") if part.strip()]
    elif allow_comma_list and "," in value:
        entries = [part.strip() for part in value.split(",") if part.strip()]

    if entries is not None:
        for idx in gpu_indices:
            if 0 <= idx < len(entries):
                return entries[idx]
        raise ValueError(
            f"{env_name} has {len(entries)} entries, none for GPU index {gpu_indices}"
        )
    return value


def _candidate_gpu_indices(device_index: int | None) -> tuple[int, ...]:
    """Ordered `(physical_id, local_index)` candidates for per-GPU lookups."""
    local_idx = device_index
    if local_idx is None:
        try:
            if torch.accelerator.is_available():
                local_idx = torch.accelerator.current_device_index()
        except Exception:
            local_idx = None
    if local_idx is None:
        return (0,)
    indices: list[int] = []
    try:
        physical_id = current_platform.device_id_to_physical_device_id(local_idx)
        if isinstance(physical_id, int):
            indices.append(physical_id)
    except Exception:
        pass
    if local_idx not in indices:
        indices.append(local_idx)
    return tuple(indices)


def _rdma_device_from_pcie_mapping(device_index: int | None) -> str:
    """Resolve this GPU's RDMA device(s) from `VLLM_GPU_NIC_PCIE_MAPPING`."""
    raw = envs.VLLM_GPU_NIC_PCIE_MAPPING.strip()
    if not raw or device_index is None:
        return ""
    from vllm.v1.executor.vllm_net_devices import (
        normalize_pci,
        parse_gpu_nic_mapping,
        rdma_name_for_nic_pci,
    )

    try:
        mapping = parse_gpu_nic_mapping(raw)
        pci_by_index = current_platform.get_all_gpu_pci_bus_ids()
        physical_id = current_platform.device_id_to_physical_device_id(device_index)
        gpu_bdf = pci_by_index.get(physical_id)
        if gpu_bdf is None:
            return ""
        nic_pcis = mapping.get(normalize_pci(gpu_bdf))
        if not nic_pcis:
            return ""
        return ",".join(rdma_name_for_nic_pci(nic_pci) for nic_pci in nic_pcis)
    except Exception as e:
        logger.warning(
            "Failed to resolve Mooncake RDMA device from VLLM_GPU_NIC_PCIE_MAPPING "
            "for GPU %s: %s",
            device_index,
            e,
        )
        return ""


def _get_interface_ipv4(ifname: str) -> str | None:
    """Return the IPv4 address bound to Linux network interface `ifname`."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            packed = struct.pack("256s", ifname[:15].encode("utf-8"))
            res = fcntl.ioctl(sock.fileno(), _SIOCGIFADDR, packed)
            ip = socket.inet_ntoa(res[20:24])
            return ip if ip and not ip.startswith("127.") else None
    except OSError:
        return None


def _resolve_ip_for_rdma_device(
    rdma_device: str,
    *,
    infiniband_root: Path | None = None,
) -> str | None:
    """Map an RDMA device name (e.g. `mlx5_2`) to its RoCE netdev IPv4 address."""
    root = _INFINIBAND_SYSFS if infiniband_root is None else infiniband_root
    for token in rdma_device.split(","):
        dev = _clean_rdma_device_token(token)
        if not dev:
            continue
        net_dir = root / dev / "device" / "net"
        if not net_dir.is_dir():
            continue
        for iface_dir in sorted(net_dir.iterdir(), key=lambda p: p.name):
            ip = _get_interface_ipv4(iface_dir.name)
            if ip:
                return ip
    return None


def resolve_mooncake_rdma_endpoint(
    *,
    device_index: int | None = None,
    device_name: str | None = None,
    local_hostname: str | None = None,
) -> tuple[str, str]:
    """Resolve `(local_hostname, rdma_device_name)` for Mooncake weight seeding.

    Device resolution priority:
    1. Explicit `device_name` argument.
    2. `VLLM_WEIGHT_CACHE_RDMA_DEVICE`.
    3. `VLLM_GPU_NIC_PCIE_MAPPING` for the rank's GPU.
    4. `UCX_NET_DEVICES`, then `NCCL_IB_HCA`.
    5. `""` (Mooncake auto-discovery / backward-compatible default).

    Hostname resolution priority:
    1. Explicit `local_hostname` argument.
    2. `VLLM_WEIGHT_CACHE_RDMA_HOST`.
    3. IPv4 address of the netdev backing the resolved RDMA device (RoCE rail).
    4. `get_ip()` (backward-compatible default).
    """
    gpu_indices = _candidate_gpu_indices(device_index)
    local_gpu_idx = device_index if device_index is not None else gpu_indices[-1]

    if device_name is not None:
        resolved_device = _normalize_rdma_device_list(device_name)
    elif env_device := envs.VLLM_WEIGHT_CACHE_RDMA_DEVICE:
        selected = _lookup_indexed_mapping(
            env_device,
            gpu_indices,
            allow_comma_list=False,
            env_name="VLLM_WEIGHT_CACHE_RDMA_DEVICE",
        )
        resolved_device = _normalize_rdma_device_list(selected)
    elif pcie_device := _rdma_device_from_pcie_mapping(local_gpu_idx):
        resolved_device = _normalize_rdma_device_list(pcie_device)
    elif ucx_devs := _normalize_rdma_device_list(os.getenv("UCX_NET_DEVICES", "")):
        resolved_device = ucx_devs
    elif nccl_hca := _normalize_rdma_device_list(os.getenv("NCCL_IB_HCA", "")):
        resolved_device = nccl_hca
    else:
        resolved_device = ""

    if local_hostname:
        resolved_host = local_hostname.strip()
    elif env_host := envs.VLLM_WEIGHT_CACHE_RDMA_HOST:
        resolved_host = _lookup_indexed_mapping(
            env_host,
            gpu_indices,
            allow_comma_list=True,
            env_name="VLLM_WEIGHT_CACHE_RDMA_HOST",
        )
    elif resolved_device and (rail_ip := _resolve_ip_for_rdma_device(resolved_device)):
        resolved_host = rail_ip
    else:
        resolved_host = get_ip()

    return resolved_host, resolved_device


class MooncakeMover(WeightMover):
    """Pull storages through the Mooncake TransferEngine."""

    name = MOONCAKE_BACKEND

    def __init__(
        self,
        protocol: str | None = None,
        *,
        device_index: int | None = None,
        device_name: str | None = None,
        local_hostname: str | None = None,
    ):
        self.protocol = protocol or envs.VLLM_WEIGHT_CACHE_RDMA_PROTOCOL or "rdma"
        self.device_index = device_index
        self._explicit_device_name = device_name
        self._explicit_local_hostname = local_hostname
        self._engine = None
        self._source_session: str | None = None
        # Mooncake refuses to register memory twice, so each allocation is
        # registered once and serves every later mirror.
        self._registered: dict[int, int] = {}

    def _initialize_engine(self):
        local_hostname, device_name = resolve_mooncake_rdma_endpoint(
            device_index=self.device_index,
            device_name=self._explicit_device_name,
            local_hostname=self._explicit_local_hostname,
        )
        logger.info(
            "Initializing Mooncake weight-cache TransferEngine "
            "(host=%s, protocol=%s, device=%r, gpu=%s)",
            local_hostname,
            self.protocol,
            device_name,
            self.device_index,
        )
        engine = TransferEngine()
        if (
            engine.initialize(
                local_hostname, "P2PHANDSHAKE", self.protocol, device_name
            )
            != 0
        ):
            raise RuntimeError(
                "Mooncake TransferEngine initialization failed "
                f"(host={local_hostname!r}, protocol={self.protocol!r}, "
                f"device={device_name!r})"
            )
        return engine, join_host_port(local_hostname, engine.get_rpc_port())

    def _get_engine(self):
        if self._engine is None:
            self._engine, self._source_session = self._initialize_engine()
        return self._engine

    def prepare_seed(self, storages: list["StorageRecord"]) -> dict:
        engine = self._get_engine()
        regions = [
            [
                record.storage.data_ptr() + record.byte_offset,
                record.storage.nbytes() - record.byte_offset,
            ]
            for record in storages
        ]
        allocations = {
            record.storage.data_ptr(): record.storage.nbytes() for record in storages
        }
        new = [
            (pointer, nbytes)
            for pointer, nbytes in allocations.items()
            if nbytes and pointer not in self._registered
        ]
        if new:
            pointers, lengths = (list(column) for column in zip(*new))
            if engine.batch_register_memory(pointers, lengths) != 0:
                raise RuntimeError("Mooncake failed to register weight-cache storages")
            self._registered.update(new)
        return {
            "backend": self.name,
            "session": self._source_session,
            "regions": regions,
        }

    def copy_into(
        self,
        storages: list[Mapping],
        seed: Mapping,
        buffers: list[torch.Tensor],
    ) -> None:
        session = seed.get("session")
        if not session:
            raise RuntimeError("Source daemon did not publish a Mooncake session")
        regions = seed.get("regions")
        if not isinstance(regions, list) or len(regions) != len(storages):
            raise RuntimeError("Source daemon published no region per storage")
        transfers = [
            (buffer.data_ptr(), remote_pointer, buffer.nbytes)
            for buffer, (remote_pointer, _) in zip(buffers, regions)
            if buffer.nbytes
        ]
        if not transfers:
            return
        local_pointers, remote_pointers, lengths = (
            list(column) for column in zip(*transfers)
        )
        engine, _ = self._initialize_engine()
        if engine.batch_register_memory(local_pointers, lengths) != 0:
            raise RuntimeError("Mooncake failed to register mirror storages")

        try:
            ret = engine.batch_transfer_sync_read(
                session, local_pointers, remote_pointers, lengths
            )
            if ret != 0:
                raise RuntimeError(f"Mooncake weight-cache read failed: {ret}")
            ret = engine.batch_unregister_memory(local_pointers)
            if ret != 0:
                raise RuntimeError(f"Mooncake mirror unregistration failed: {ret}")
        except Exception:
            # A failed call may leave tasks or registrations using the buffers.
            _retained_copies.append((engine, buffers))
            raise

    def release(self) -> None:
        if self._engine is not None and self._registered:
            ret = self._engine.batch_unregister_memory(list(self._registered))
            if ret != 0:
                raise RuntimeError(
                    "Mooncake failed to unregister weight-cache storages with "
                    f"status {ret}; registrations were retained"
                )
            self._registered.clear()
