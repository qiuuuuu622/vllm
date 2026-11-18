# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-rank post-processed model weights on local storage.

The aligned file and double-buffered O_DIRECT read path are adapted from
vllm-project/vllm#65981.
"""

import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.config.utils import hash_config, hash_factors
from vllm.distributed.parallel_state import get_tp_group, get_world_group
from vllm.distributed.utils import all_reduce_int
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.weight_cache.utils import (
    EXPORTED_MODEL_ATTRS,
    export_model_attrs,
)
from vllm.model_executor.model_loader.weight_snapshot_state import (
    collect_state,
    describe_state,
    restore_scales,
)
from vllm.model_executor.model_loader.weight_utils import (
    filter_safetensors_files_by_weight_name,
    prefetch_checkpoint_files,
)
from vllm.models.deepseek_v41.nvidia.dspark_checkpoint import (
    is_dspark_checkpoint_weight,
    shared_dspark_checkpoint,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)
_ALIGN = 4096
_CHUNK = 256 << 20
_HEADER_LIMIT = 16 << 20
_SCHEMA = 2
_SNAPSHOT_LOAD_FORMATS = {
    "auto",
    "hf",
    "safetensors",
    "instanttensor",
    "fastsafetensors",
}


def _aligned(size: int) -> int:
    return (size + _ALIGN - 1) // _ALIGN * _ALIGN


def _checkpoint(src: str) -> list[tuple]:
    directory = Path(src)
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise ValueError("Weight snapshots require a local safetensors checkpoint")
    files += [
        directory / name
        for name in ("config.json", "model.safetensors.index.json")
        if (directory / name).is_file()
    ]
    result = []
    for path in files:
        stat = path.stat()
        result.append((path.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return result


def _fingerprint(
    config: VllmConfig,
    model_config: ModelConfig,
    source: str,
    role: str,
    prefix: str,
) -> str:
    spec = config.speculative_config
    return hash_factors(
        {
            "schema": _SCHEMA,
            "config": hash_config(config),
            "model": hash_config(model_config),
            "role": role,
            "prefix": prefix,
            "method": spec.method if spec is not None else None,
            "tp_world_size": get_tp_group().world_size,
            "env": envs.compile_factors(),
            "checkpoint": _checkpoint(source),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "capability": torch.cuda.get_device_capability(),
        }
    )


def _read_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        if size <= 0 or size > _HEADER_LIMIT:
            raise ValueError(f"Invalid weight snapshot header size in {path}")
        raw = file.read(size)
        if len(raw) != size:
            raise ValueError(f"Truncated weight snapshot header in {path}")
        header = json.loads(raw)
        if header["schema"] != _SCHEMA or header["key"] != path.stem:
            raise ValueError(f"Invalid weight snapshot identity in {path}")
        start = _aligned(size + 8)
        end = start + sum(_aligned(t["nbytes"]) for t in header["tensors"])
        if os.fstat(file.fileno()).st_size != end:
            raise ValueError(f"Invalid weight snapshot length in {path}")
    return header, start


def _save(model: nn.Module, path: Path) -> None:
    torch.accelerator.synchronize()
    start = time.perf_counter()
    state = collect_state(model)
    header = json.dumps(
        {
            "schema": _SCHEMA,
            "key": path.stem,
            "tensors": describe_state(state),
            "scales": state.scales,
            "model_attrs": export_model_attrs(model),
        }
    ).encode()
    if not state.tensors or len(header) > _HEADER_LIMIT:
        raise ValueError("Invalid weight snapshot tensor inventory")
    offset = _aligned(len(header) + 8)
    staging = torch.empty(_CHUNK, dtype=torch.uint8, pin_memory=True)
    data = memoryview(staging.numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as file:
            file.write(len(header).to_bytes(8, "little") + header)
            file.write(b"\0" * (offset - 8 - len(header)))
            for tensor in state.tensors.values():
                source = tensor.detach().contiguous().view(-1).view(torch.uint8)
                for chunk in source.split(_CHUNK):
                    staging[: chunk.numel()].copy_(chunk)
                    file.write(data[: chunk.numel()])
                file.write(b"\0" * (_aligned(source.numel()) - source.numel()))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    logger.info(
        "Weight snapshot saved: %.2f GiB in %.2f s to %s",
        path.stat().st_size / 2**30,
        time.perf_counter() - start,
        path,
    )


@torch.no_grad()
def _restore(model: nn.Module, path: Path, header: dict[str, Any], offset: int) -> None:
    state = collect_state(model)
    descriptors = describe_state(state)
    if descriptors != header["tensors"]:
        current = {t["key"]: t for t in descriptors}
        saved = {t["key"]: t for t in header["tensors"]}
        mismatches = sorted(
            k for k in current.keys() | saved.keys() if current.get(k) != saved.get(k)
        )
        raise ValueError(
            f"Weight snapshot tensor layout differs on {len(mismatches)} entries: "
            f"{mismatches[:8]}"
        )
    if {k: v.keys() for k, v in state.scales.items()} != {
        k: v.keys() for k, v in header["scales"].items()
    }:
        raise ValueError("Weight snapshot scale inventory differs")

    buffers = [
        torch.empty(_CHUNK, dtype=torch.uint8, pin_memory=True) for _ in range(2)
    ]
    views = [memoryview(buf.numpy()) for buf in buffers]
    events = [torch.cuda.Event(), torch.cuda.Event()]
    torch.accelerator.synchronize()
    start = time.perf_counter()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        i = 0
        for tensor in state.tensors.values():
            dst = tensor.detach()
            if dst.is_contiguous():
                target = dst.view(-1).view(torch.uint8)
            else:
                target = torch.empty(dst.nbytes, dtype=torch.uint8, device=dst.device)
            for off in range(0, target.numel(), _CHUNK):
                size = min(_CHUNK, target.numel() - off)
                read_size = _aligned(size)
                events[i].synchronize()
                if os.preadv(fd, [views[i][:read_size]], offset + off) != read_size:
                    raise OSError(f"Short weight snapshot read in {path}")
                target[off : off + size].copy_(
                    buffers[i][:size], non_blocking=target.is_cuda
                )
                events[i].record()
                i ^= 1
            if not dst.is_contiguous():
                dst.copy_(target.view(dst.dtype).view(dst.shape))
            offset += _aligned(target.numel())
    finally:
        torch.accelerator.synchronize()
        os.close(fd)
    restore_scales(model, header["scales"])
    for name in EXPORTED_MODEL_ATTRS:
        if name in header["model_attrs"]:
            setattr(model, name, header["model_attrs"][name])
    logger.info(
        "Weight snapshot restored: %.2f GiB in %.2f s from %s",
        path.stat().st_size / 2**30,
        time.perf_counter() - start,
        path,
    )


def _prefetch_draft_shards(config: VllmConfig) -> None:
    load_config = config.load_config
    if load_config.safetensors_load_strategy != "prefetch":
        return
    checkpoint = shared_dspark_checkpoint(config)
    if checkpoint is None:
        return
    files = sorted(str(p) for p in Path(checkpoint).glob("*.safetensors"))
    draft_files = filter_safetensors_files_by_weight_name(
        files, lambda name: not is_dspark_checkpoint_weight(name)
    )
    if 0 < len(draft_files) < len(files):
        # Wait for all ranks to finish the checkpoint eviction in model init.
        get_world_group().barrier()
        logger.info_once(
            "Prefetching %d DSpark shards during target snapshot restore",
            len(draft_files),
        )
        prefetch_checkpoint_files(
            draft_files,
            num_prefetch_threads=load_config.safetensors_prefetch_num_threads,
            block_size=load_config.safetensors_prefetch_block_size,
        )


def load_model_snapshot(
    loader: BaseModelLoader,
    config: VllmConfig,
    model_config: ModelConfig,
    prefix: str,
) -> nn.Module:
    """Load an eligible target or draft before model sharing is applied."""
    spec = config.speculative_config
    is_draft = spec is not None and model_config is spec.draft_model_config
    role = str(spec.method) if is_draft and spec is not None else "target"
    if (
        loader.load_config.load_format not in _SNAPSHOT_LOAD_FORMATS
        or (is_draft and role not in ("dflash", "mtp"))
        or (not is_draft and model_config is not config.model_config)
    ):
        return loader.load_model(config, model_config, prefix)

    parallel = config.parallel_config
    if (
        not current_platform.is_cuda()
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.enable_eplb
        or config.lora_config is not None
        or (config.engram_config and config.engram_config.dp_shared_memory)
    ):
        raise ValueError(
            "Weight snapshots require a single CUDA replica with PP=1, "
            "static expert placement and unshared model weights"
        )
    root = envs.VLLM_WEIGHT_SNAPSHOT_DIR
    assert root is not None
    source = model_config.model_weights or model_config.model
    key = _fingerprint(config, model_config, source, role, prefix)
    world = get_world_group()
    path = Path(root) / role / f"{key}-rank{world.rank}.bin"
    if not all_reduce_int(world.cpu_group, int(path.is_file())):
        model = loader.load_model(config, model_config, prefix)
        _save(model, path)
        return model

    header, offset = _read_header(path)
    start = time.perf_counter()
    model = DummyModelLoader(LoadConfig(load_format="dummy")).load_model(
        config, model_config, prefix
    )
    logger.info(
        "Weight snapshot %s model built in %.2f s", role, time.perf_counter() - start
    )
    if not is_draft:
        _prefetch_draft_shards(config)
    _restore(model, path, header, offset)
    return model
