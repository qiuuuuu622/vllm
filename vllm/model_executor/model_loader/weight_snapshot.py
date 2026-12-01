# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-rank post-processed model weights on local storage.

The aligned payload and double-buffered GPU copies are adapted from
vllm-project/vllm#65981.
"""

import os
import time
from pathlib import Path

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
from vllm.model_executor.model_loader.weight_snapshot_store import (
    CHUNK,
    SnapshotManifest,
    aligned,
    read_manifest,
    save_snapshot,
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
# Snapshot identity is versioned independently from the manifest format.
_FINGERPRINT_VERSION = 7
# Configs whose compile factors can change the processed weights a snapshot holds
# (sharding, quantization, kernel layouts, drafter). Scheduling, caching, KV
# transfer, compilation and observability settings leave the weights alone, so
# changing them keeps the snapshot.
_WEIGHT_CONFIGS = (
    "model_config",
    "parallel_config",
    "device_config",
    "load_config",
    "offload_config",
    "attention_config",
    "lora_config",
    "speculative_config",
    "kernel_config",
    "engram_config",
)
_SNAPSHOT_LOAD_FORMATS = {
    "auto",
    "hf",
    "safetensors",
    "instanttensor",
    "fastsafetensors",
}


def _checkpoint(src: str) -> list[tuple]:
    """Identify the checkpoint by file name, size and modification time in
    whole seconds.

    The change time and the sub-second part are left out: copies keep
    modification times at different precisions (tar and scp -p whole seconds,
    cp -p and rsync -a nanoseconds), and all of them share the identity, so
    their hosts can share snapshots.
    """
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
        result.append((path.name, stat.st_size, stat.st_mtime_ns // 1_000_000_000))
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
            "schema": _FINGERPRINT_VERSION,
            "config": hash_factors(
                {
                    name: {} if part is None else part.compile_factors()
                    for name in _WEIGHT_CONFIGS
                    for part in (getattr(config, name, None),)
                }
            ),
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


@torch.no_grad()
def _restore(
    model: nn.Module, path: Path, manifest: SnapshotManifest, payload: Path
) -> None:
    state = collect_state(model)
    descriptors = describe_state(state)
    if descriptors != manifest.tensors:
        current = {t["key"]: t for t in descriptors}
        saved = {t["key"]: t for t in manifest.tensors}
        mismatches = sorted(
            k for k in current.keys() | saved.keys() if current.get(k) != saved.get(k)
        )
        raise ValueError(
            f"Weight snapshot tensor layout differs on {len(mismatches)} entries: "
            f"{mismatches[:8]}"
        )
    if {k: v.keys() for k, v in state.scales.items()} != {
        k: v.keys() for k, v in manifest.scales.items()
    }:
        raise ValueError("Weight snapshot scale inventory differs")

    buffers = [torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    views = [memoryview(buf.numpy()) for buf in buffers]
    events = [torch.cuda.Event(), torch.cuda.Event()]
    torch.accelerator.synchronize()
    start = time.perf_counter()
    fd = os.open(payload, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        i = offset = 0
        for tensor in state.tensors.values():
            dst = tensor.detach()
            if dst.is_contiguous():
                target = dst.view(-1).view(torch.uint8)
            else:
                target = torch.empty(dst.nbytes, dtype=torch.uint8, device=dst.device)
            for off in range(0, target.numel(), CHUNK):
                size = min(CHUNK, target.numel() - off)
                read_size = aligned(size)
                events[i].synchronize()
                if os.preadv(fd, [views[i][:read_size]], offset + off) != read_size:
                    raise OSError(f"Short weight snapshot read in {payload}")
                target[off : off + size].copy_(
                    buffers[i][:size], non_blocking=target.is_cuda
                )
                events[i].record()
                i ^= 1
            if not dst.is_contiguous():
                dst.copy_(target.view(dst.dtype).view(dst.shape))
            offset += aligned(target.numel())
    finally:
        torch.accelerator.synchronize()
        os.close(fd)
    restore_scales(model, manifest.scales)
    for name in EXPORTED_MODEL_ATTRS:
        if name in manifest.model_attrs:
            setattr(model, name, manifest.model_attrs[name])
    logger.info(
        "Weight snapshot restored: %.2f GiB in %.2f s from %s",
        manifest.nbytes / 2**30,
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
    path = Path(root) / role / f"{key}-rank{world.rank}.json"
    if not all_reduce_int(world.cpu_group, int(path.is_file())):
        model = loader.load_model(config, model_config, prefix)
        torch.accelerator.synchronize()
        start = time.perf_counter()
        nbytes = save_snapshot(path, collect_state(model), export_model_attrs(model))
        logger.info(
            "Weight snapshot saved: %.2f GiB in %.2f s to %s",
            nbytes / 2**30,
            time.perf_counter() - start,
            path,
        )
        return model

    manifest, payload = read_manifest(path)
    start = time.perf_counter()
    model = DummyModelLoader(LoadConfig(load_format="dummy")).load_model(
        config, model_config, prefix
    )
    logger.info(
        "Weight snapshot %s model built in %.2f s", role, time.perf_counter() - start
    )
    if not is_draft:
        _prefetch_draft_shards(config)
    _restore(model, path, manifest, payload)
    return model
