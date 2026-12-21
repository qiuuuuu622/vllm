# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-rank post-processed model weights on local storage.

A snapshot is found by the weight identity (`weight_snapshot_key`) and the
tensor inventory of the freshly built model, so a configuration that resizes
a buffer saved with the weights gets its own snapshot. The double-buffered
GPU copies are adapted from vllm-project/vllm#65981.
"""

import hashlib
import time
from pathlib import Path
from typing import Any

import msgspec
import torch
from torch import nn
from torch.distributed import ProcessGroup, ReduceOp

import vllm.envs as envs
from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.distributed.parallel_state import get_tp_group, get_world_group
from vllm.distributed.utils import all_reduce_int
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import (
    BaseModelLoader,
    bind_model_loader,
)
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.weight_snapshot_key import (
    identity_differences,
    identity_key,
    orthogonal_env_normalized_identity,
    snapshot_identity,
)
from vllm.model_executor.model_loader.weight_snapshot_save import save_snapshot
from vllm.model_executor.model_loader.weight_snapshot_state import (
    SnapshotState,
    collect_state,
    describe_state,
    restore_scales,
)
from vllm.model_executor.model_loader.weight_snapshot_store import (
    SnapshotManifest,
    describe_tensors,
    load_blobs,
    read_manifest,
)
from vllm.model_executor.model_loader.weight_utils import (
    filter_safetensors_files_by_weight_name,
    prefetch_checkpoint_files,
)
from vllm.model_executor.utils import (
    is_restoring_weight_snapshot as is_restoring_weight_snapshot,
)
from vllm.model_executor.utils import (
    weight_snapshot_restore_context,
)
from vllm.models.deepseek_v41.nvidia.dspark_checkpoint import (
    is_dspark_checkpoint_weight,
    shared_dspark_checkpoint,
)
from vllm.platforms import current_platform
from vllm.preload.utils import EXPORTED_MODEL_ATTRS, export_model_attrs

logger = init_logger(__name__)
_SNAPSHOT_LOAD_FORMATS = {
    "auto",
    "hf",
    "safetensors",
    "instanttensor",
    "fastsafetensors",
}
_SNAPSHOT_DRAFT_ROLES = ("dflash", "mtp", "dspark")


class _WorldRanks:
    def __init__(self, group: ProcessGroup) -> None:
        self.group = group

    def all(self, ok: bool) -> bool:
        return all_reduce_int(self.group, int(ok), ReduceOp.MIN) == 1

    def gather(self, item: Any) -> list[Any]:
        items: list[Any] = [None] * self.group.size()
        torch.distributed.all_gather_object(items, item, group=self.group)
        return items


class _ManifestHead(msgspec.Struct):
    identity: dict[str, Any] = {}


def layout_digest(model: nn.Module) -> str:
    """Digest of the tensor inventory of a model, shapes and dtypes only."""
    raw = msgspec.json.encode(describe_state(collect_state(model)))
    return hashlib.sha256(raw).hexdigest()[:16]


def _usable_manifest(path: Path) -> SnapshotManifest | None:
    if not path.is_file():
        return None
    try:
        return read_manifest(path)
    except Exception as exc:
        logger.warning("Weight snapshot %s is unusable: %s", path, exc)
        return None


def _has_legacy_excluded_tensors(manifest: SnapshotManifest) -> bool:
    return any(
        any(sub in t.key for sub in _LEGACY_EXCLUDED_KEY_SUBSTRINGS)
        for t in manifest.tensors
    )


def _newest_first(paths: list[Path]) -> list[Path]:
    def _sort_key(path: Path) -> tuple[int, str]:
        try:
            return (-path.stat().st_mtime_ns, path.name)
        except OSError:
            return (0, path.name)

    return sorted(paths, key=_sort_key)


def find_compatible_snapshot(
    directory: Path,
    identity: dict[str, Any],
    rank: int,
    *,
    layout: str | None = None,
    allow_legacy_layout: bool = False,
) -> tuple[Path, SnapshotManifest] | None:
    """Find an exact-key snapshot or (when ignoring code hash) an existing
    snapshot differing only in orthogonal runtime env keys.

    When `allow_legacy_layout=True` and `layout` is given, also matches an
    existing same-identity manifest whose recorded layout only differed because
    it predates `_LEGACY_EXCLUDED_KEY_SUBSTRINGS` exclusions; `_restore()`
    still enforces an exact match on every remaining weight tensor.
    """
    key = identity_key(identity)
    exact: Path | None = None
    if layout is not None:
        exact = directory / f"{key}-{layout}-rank{rank}.json"
        if (manifest := _usable_manifest(exact)) is not None:
            return exact, manifest
        if allow_legacy_layout and directory.is_dir():
            for candidate in _newest_first(
                list(directory.glob(f"{key}-*-rank{rank}.json"))
            ):
                if candidate == exact:
                    continue
                manifest = _usable_manifest(candidate)
                if manifest is not None and _has_legacy_excluded_tensors(manifest):
                    return candidate, manifest
    elif directory.is_dir():
        for candidate in _newest_first(
            list(directory.glob(f"{key}-*-rank{rank}.json"))
        ):
            if (manifest := _usable_manifest(candidate)) is not None:
                return candidate, manifest

    if not envs.VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH or not directory.is_dir():
        return None

    target_norm = orthogonal_env_normalized_identity(identity)
    checked: set[Path] = set()
    if layout is not None:
        for candidate in _newest_first(
            list(directory.glob(f"*-{layout}-rank{rank}.json"))
        ):
            checked.add(candidate)
            try:
                head = msgspec.json.decode(candidate.read_bytes(), type=_ManifestHead)
            except Exception:
                continue
            if orthogonal_env_normalized_identity(head.identity) != target_norm:
                continue
            if (manifest := _usable_manifest(candidate)) is not None:
                return candidate, manifest
        if not allow_legacy_layout:
            return None

    for candidate in _newest_first(list(directory.glob(f"*-rank{rank}.json"))):
        if candidate in checked:
            continue
        try:
            head = msgspec.json.decode(candidate.read_bytes(), type=_ManifestHead)
        except Exception:
            continue
        if orthogonal_env_normalized_identity(head.identity) != target_norm:
            continue
        manifest = _usable_manifest(candidate)
        if manifest is None:
            continue
        if layout is None or _has_legacy_excluded_tensors(manifest):
            return candidate, manifest
    return None


def explain_miss(directory: Path, name: str, identity: dict[str, Any]) -> None:
    """Log what differs from the closest snapshot of the same rank."""
    rank = name.rsplit("-", 1)[1]
    ignore_code = envs.VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH
    target = orthogonal_env_normalized_identity(identity) if ignore_code else identity
    closest: tuple[int, str, list[str]] | None = None
    for path in directory.glob(f"*-{rank}.json"):
        try:
            head = msgspec.json.decode(path.read_bytes(), type=_ManifestHead)
        except Exception:
            continue
        saved = (
            orthogonal_env_normalized_identity(head.identity)
            if ignore_code
            else head.identity
        )
        differences = identity_differences(saved, target)
        if closest is None or len(differences) < closest[0]:
            closest = (len(differences), path.stem, differences)
    if closest is None:
        logger.info("Weight snapshot %s: none saved yet in %s", name, directory)
    elif closest[2]:
        logger.info(
            "Weight snapshot %s: the closest one, %s, differs in %s",
            name,
            closest[1],
            ", ".join(closest[2][:16]),
        )
    else:
        logger.info(
            "Weight snapshot %s: %s has the same identity and another tensor "
            "layout (a buffer saved with the weights changed size)",
            name,
            closest[1],
        )


_LEGACY_EXCLUDED_KEY_SUBSTRINGS = (
    ".prepare_finalize.",
    ".index_group.",
    ".dcp_gather_workspace.",
    ".packed_decode_scratch",
    "/topk_indices_buffer",
    "/_topk_indices_buffer",
    ".topk_indices_buffer",
    "._topk_indices_buffer",
    "/sample_sequential.markov_embed",
    "/sample_sequential.partial_",
    "/sample_sequential.sm120_partial_",
    "/sample_sequential.step_embeds",
    "/recoverssm_records.",
    ".recoverssm_records.",
    "/recoverssm_verify.",
    ".recoverssm_verify.",
    "/_replayssm_rand_seed",
    "._replayssm_rand_seed",
)


def _without_legacy_excluded_tensors(
    state: SnapshotState, manifest: SnapshotManifest
) -> SnapshotManifest:
    """Drop runtime-only tensors recorded by pre-exclusion snapshots.

    Snapshots written before runtime scratch objects (`FusedMoEPrepareAndFinalize`,
    `SparseMLAIndexGroup`, `DCPGatherWorkspace`, `FusedMarkovSampler`) and
    scratch buffers (`topk_indices_buffer`, `packed_decode_scratch`) were
    excluded may still list those transient tensors. They are freshly allocated
    on restore, so dropping them from legacy manifests preserves compatibility
    while still enforcing exact matching on every real weight tensor.
    """
    absent = tuple(
        sub
        for sub in _LEGACY_EXCLUDED_KEY_SUBSTRINGS
        if not any(sub in key for key in state.tensors)
    )
    if not absent:
        return manifest
    filtered = [
        t for t in manifest.tensors if not any(sub in t.key for sub in absent)
    ]
    if len(filtered) == len(manifest.tensors):
        return manifest
    return msgspec.structs.replace(manifest, tensors=filtered)


@torch.no_grad()
def _restore(model: nn.Module, path: Path, manifest: SnapshotManifest) -> None:
    state = collect_state(model)
    manifest = _without_legacy_excluded_tensors(state, manifest)
    current = describe_tensors(state)
    saved = [msgspec.structs.replace(t, digest="") for t in manifest.tensors]
    if current != saved:
        now = {t.key: t for t in current}
        then = {t.key: t for t in saved}
        mismatches = sorted(
            k for k in now.keys() | then.keys() if now.get(k) != then.get(k)
        )
        raise ValueError(
            f"Weight snapshot {path} differs from the processed model on "
            f"{len(mismatches)} tensors: {mismatches[:8]}. A setting that "
            "changes the processed weights is missing from the snapshot identity."
        )
    if {k: v.keys() for k, v in state.scales.items()} != {
        k: v.keys() for k, v in manifest.scales.items()
    }:
        raise ValueError(f"Weight snapshot {path} scale inventory differs")

    start = time.perf_counter()
    load_blobs(path.parent.parent, manifest, list(state.tensors.values()))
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


def _prefetch_draft_shards(config: VllmConfig, snapshot_root: str) -> None:
    load_config = config.load_config
    if load_config.safetensors_load_strategy != "prefetch":
        return
    checkpoint = shared_dspark_checkpoint(config)
    if checkpoint is None:
        return
    world = get_world_group()
    draft_dir = Path(snapshot_root) / "dspark"
    if draft_dir.is_dir() and any(draft_dir.glob(f"*-rank{world.rank}.json")):
        return
    files = sorted(str(p) for p in Path(checkpoint).glob("*.safetensors"))
    draft_files = filter_safetensors_files_by_weight_name(
        files, lambda name: not is_dspark_checkpoint_weight(name)
    )
    if 0 < len(draft_files) < len(files):
        # Wait for all ranks to finish the checkpoint eviction in model init.
        world.barrier()
        logger.info_once(
            "Prefetching %d DSpark shards during target snapshot restore",
            len(draft_files),
        )
        prefetch_checkpoint_files(
            draft_files,
            num_prefetch_threads=load_config.safetensors_prefetch_num_threads,
            block_size=load_config.safetensors_prefetch_block_size,
        )


def _supports_weight_snapshot() -> bool:
    return bool(
        current_platform.device_type
        and not current_platform.is_cpu()
        and not current_platform.is_tpu()
        and current_platform.is_pin_memory_available()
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
        or (is_draft and role not in _SNAPSHOT_DRAFT_ROLES)
        or (not is_draft and model_config is not config.model_config)
    ):
        return loader.load_model(config, model_config, prefix)

    # Every rank loads the same models, so the world group decides; its rank
    # is unique across data-parallel replicas.
    parallel = config.parallel_config
    if (
        not _supports_weight_snapshot()
        or parallel.pipeline_parallel_size != 1
        or parallel.enable_elastic_ep
        or config.lora_config is not None
        or (config.engram_config and config.engram_config.dp_shared_memory)
    ):
        raise ValueError(
            "Weight snapshots require an accelerator platform with pinned host "
            "memory, PP=1, a fixed data-parallel world and unshared model weights "
            "without LoRA"
        )
    root = envs.VLLM_WEIGHT_SNAPSHOT_DIR
    if envs.VLLM_WEIGHT_SNAPSHOT_VRAM_SOCKET:
        from vllm.model_executor.model_loader.weight_snapshot_vram import (
            load_model_vram_snapshot,
        )

        vram_model = load_model_vram_snapshot(
            loader, config, model_config, prefix, role=role
        )
        if vram_model is not None:
            return vram_model
        if not root:
            return loader.load_model(config, model_config, prefix)
    assert root is not None
    world = get_world_group()
    source = model_config.model_weights or model_config.model
    identity = snapshot_identity(
        config, model_config, source, role, prefix, get_tp_group().world_size
    )
    model = loader.initialize(config, model_config, prefix)
    directory = Path(root) / role
    layout = layout_digest(model)
    name = f"{identity_key(identity)}-{layout}-rank{world.rank}"
    path = directory / f"{name}.json"
    found = find_compatible_snapshot(
        directory, identity, world.rank, layout=layout, allow_legacy_layout=True
    )
    if found is not None:
        restore_path, manifest = found
        if restore_path != path and world.rank == 0:
            logger.info(
                "Weight snapshot %s matched existing %s after ignoring "
                "orthogonal runtime env keys or excluded runtime scratch buffers",
                name,
                restore_path.stem,
            )
    else:
        restore_path, manifest = path, None
    if all_reduce_int(world.cpu_group, int(manifest is not None)):
        assert manifest is not None
        start = time.perf_counter()
        with weight_snapshot_restore_context():
            DummyModelLoader(
                LoadConfig(load_format="dummy"), fill_weights=False
            ).load_into(model, config, model_config)
        bind_model_loader(model, loader)
        logger.info(
            "Weight snapshot %s model built in %.2f s",
            role,
            time.perf_counter() - start,
        )
        if not is_draft:
            _prefetch_draft_shards(config, root)
        _restore(model, restore_path, manifest)
        return model

    if world.rank == 0 and manifest is not None:
        logger.info("Weight snapshot %s: another rank has no usable snapshot", name)
    elif world.rank == 0:
        explain_miss(directory, name, identity)
    model = loader.load_into(model, config, model_config)
    torch.accelerator.synchronize()
    start = time.perf_counter()
    saved = save_snapshot(
        path,
        collect_state(model),
        export_model_attrs(model),
        identity,
        _WorldRanks(world.cpu_group),
    )
    if saved is not None:
        logger.info(
            "Weight snapshot saved: %.2f GiB in %.2f s to %s (%.2f GiB new)",
            saved.nbytes / 2**30,
            time.perf_counter() - start,
            path,
            saved.written / 2**30,
        )
    return model
