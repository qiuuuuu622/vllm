# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV cache groups a DeepSeek-V4.1 prefill instance hands to Decode.

Both handoffs send the global Main-KV/Indexer-K groups and the encoder
compressor continuation rings (`CircularBufferManager`) that keep open
half-pairs on odd prompt lengths. `dsv41_encoder_only_prefill` adds the
encoder-side `L0..{boundary-1}` SWA and the `L{boundary}` boundary activation
cache (`HiddenStateCacheSpec`); `dsv41_exact_yoco_handoff` adds the complete
target SWA and the DSpark draft SWA instead. Every other group stays local
(`enable_kv_transfer=False`). Only the global groups are prefix-cacheable, so
Mooncake L2 stores nothing else.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import HiddenStateCacheSpec, KVCacheGroup

Match = Callable[[KVCacheGroup], set[str]]


@dataclass(frozen=True)
class _Kind:
    """One kind of transferred group. `match` gives the layer suffixes (or
    names) that make a group of this kind; they must cover all its layers."""

    label: str
    requirement: str
    match: Match
    prefix_cacheable: bool = False
    holds: Callable[[KVCacheGroup], bool] = lambda group: True
    expected: set[str] | None = None
    missing: str = ""


def _is(group: KVCacheGroup, *managers: type) -> bool:
    return issubclass(group.manager_cls, managers)


def _is_draft_layer_name(name: str) -> bool:
    return name.startswith(("draft_model.", "draft.", "speculator.")) or (
        ".draft_model." in name or ".speculator." in name
    )


def _suffixes(
    suffixes: set[str],
    skip: Callable[[KVCacheGroup], bool],
    excluded: Callable[[str], bool] = _is_draft_layer_name,
) -> Match:
    """The `suffixes` that a group's non-`excluded` layer names end with, or
    none for a `skip` group."""
    return lambda group: (
        set()
        if skip(group)
        else {
            suffix
            for name in group.layer_names
            if not excluded(name)
            for suffix in suffixes
            if name.endswith(suffix)
        }
    )


def _common_kinds(
    flag: str,
    kv_source_layer_ids: Sequence[int],
    index_source_layer_ids: Sequence[int],
    compress_ratios: Sequence[int] | None,
) -> tuple[int, _Kind, _Kind]:
    """The boundary layer and the global and compressor-ring kinds."""
    source_ids = set(kv_source_layer_ids)
    if not source_ids or not source_ids <= set(index_source_layer_ids):
        raise ValueError(
            f"{flag} requires an Indexer-K producer for every Main-KV source."
        )
    boundary = max(source_ids)
    global_suffixes = {
        suffix
        for layer_id in source_ids
        for suffix in (
            f".layers.{layer_id}.attn",
            f".layers.{layer_id}.attn.indexer.k_cache",
        )
    }
    rings = {
        f".layers.{layer_id}.attn.compressor.state_cache"
        for layer_id in source_ids
        if layer_id < boundary
        and (
            compress_ratios is None
            or (layer_id < len(compress_ratios) and compress_ratios[layer_id] > 1)
        )
    }
    global_kind = _Kind(
        "global cache",
        "global Main-KV/Indexer-K groups that do not mix with local state",
        _suffixes(
            global_suffixes,
            lambda g: _is(g, SlidingWindowManager, CircularBufferManager),
        ),
        prefix_cacheable=True,
        expected=global_suffixes,
        missing="global cache groups",
    )
    ring_kind = _Kind(
        "encoder compressor ring",
        "encoder compressor continuation rings to be dedicated "
        "non-prefix-cacheable CircularBufferManager groups",
        _suffixes(rings, lambda g: _is(g, DFlashSlidingWindowManager)),
        holds=lambda g: _is(g, CircularBufferManager),
        expected=None if compress_ratios is None else rings,
        missing="encoder compressor continuation rings",
    )
    return boundary, global_kind, ring_kind


def _select(
    flag: str,
    groups: list[KVCacheGroup],
    kinds: Sequence[_Kind],
    separate: str,
    reject_boundary_cache: bool = False,
) -> list[set[str]]:
    """Set `enable_kv_transfer` on exactly the groups of one of `kinds`,
    checking each kind's requirements and coverage; returns what each kind
    covered."""
    seen: list[set[str]] = [set() for _ in kinds]
    for group in groups:
        if reject_boundary_cache and any(
            isinstance(spec, HiddenStateCacheSpec)
            for spec in group.kv_cache_specs.values()
        ):
            raise ValueError(
                f"{flag} does not use HiddenStateCacheSpec boundary caches."
            )
        matches = [kind.match(group) for kind in kinds]
        hits = [i for i, matched in enumerate(matches) if matched]
        if len(hits) > 1:
            raise ValueError(f"{flag} requires {separate}")
        if not hits:
            group.enable_kv_transfer = False
            continue
        kind, matched, covered = kinds[hits[0]], matches[hits[0]], seen[hits[0]]
        if (
            len(matched) != len(group.layer_names)
            or group.prefix_cacheable != kind.prefix_cacheable
            or not kind.holds(group)
        ):
            raise ValueError(f"{flag} requires {kind.requirement}.")
        if matched & covered:
            raise ValueError(f"{flag} found duplicate {kind.label} groups.")
        group.enable_kv_transfer = True
        covered |= matched
    for kind, covered in zip(kinds, seen):
        if kind.expected is not None and covered != kind.expected:
            raise ValueError(
                f"{flag} is missing required {kind.missing}: "
                f"{sorted(kind.expected - covered)}."
            )
    return seen


def apply_dsv41_encoder_only_transfer_profile(
    kv_cache_groups: list[KVCacheGroup],
    kv_source_layer_ids: Sequence[int],
    index_source_layer_ids: Sequence[int],
    compress_ratios: Sequence[int] | None = None,
) -> None:
    """Select the P->D transfer groups of `dsv41_encoder_only_prefill`; the
    decoder-local `L{boundary}..` SWA and the DSpark draft groups stay local.
    """
    flag = "dsv41_encoder_only_prefill"
    boundary, global_kind, ring_kind = _common_kinds(
        flag, kv_source_layer_ids, index_source_layer_ids, compress_ratios
    )
    encoder_swa = {f".layers.{layer_id}.attn.swa_cache" for layer_id in range(boundary)}
    boundary_cache = {f".layers.{boundary}.boundary_cache"}

    def local_state(group: KVCacheGroup) -> bool:
        return _is(group, DFlashSlidingWindowManager, CircularBufferManager)

    _select(
        flag,
        kv_cache_groups,
        (
            global_kind,
            _Kind(
                "encoder SWA",
                "L0..boundary-1 SWA groups to be non-prefix-cacheable and "
                "separate from decoder-local SWA",
                _suffixes(encoder_swa, local_state),
                expected=encoder_swa,
                missing="encoder SWA layers",
            ),
            _Kind(
                "boundary cache",
                "the boundary cache group to be a dedicated non-prefix-cacheable "
                "HiddenStateCacheSpec group",
                _suffixes(boundary_cache, local_state),
                holds=lambda g: all(
                    isinstance(spec, HiddenStateCacheSpec)
                    for spec in g.kv_cache_specs.values()
                ),
                expected=boundary_cache,
                missing="boundary cache group",
            ),
            ring_kind,
        ),
        "global KV, encoder SWA, encoder compressor rings, and boundary cache "
        "groups to stay separate.",
    )


def apply_dsv41_exact_yoco_transfer_profile(
    kv_cache_groups: list[KVCacheGroup],
    kv_source_layer_ids: Sequence[int],
    index_source_layer_ids: Sequence[int],
    num_hidden_layers: int,
    compress_ratios: Sequence[int] | None = None,
    *,
    expect_draft_swa: bool = False,
) -> None:
    """Select the P->D transfer groups of `dsv41_exact_yoco_handoff`, all
    TP-replicated; it has no boundary activation cache."""
    flag = "dsv41_exact_yoco_handoff"
    _, global_kind, ring_kind = _common_kinds(
        flag, kv_source_layer_ids, index_source_layer_ids, compress_ratios
    )
    target_swa = {
        f".layers.{layer_id}.attn.swa_cache" for layer_id in range(num_hidden_layers)
    }

    def not_plain_swa(group: KVCacheGroup) -> bool:
        return not _is(group, SlidingWindowManager) or _is(
            group, DFlashSlidingWindowManager, CircularBufferManager
        )

    def is_draft_swa(name: str) -> bool:
        if not name.endswith(".attn.swa_cache"):
            return False
        if _is_draft_layer_name(name):
            return True
        # DSpark draft SWA layers register past the target's layers, e.g.
        # `model.layers.{40..42}.attn.swa_cache`.
        marker = ".layers."
        idx = name.rfind(marker)
        if idx < 0:
            return False
        lid_str, dot, _ = name[idx + len(marker) :].partition(".")
        return bool(dot) and lid_str.isdigit() and int(lid_str) >= num_hidden_layers

    seen = _select(
        flag,
        kv_cache_groups,
        (
            global_kind,
            _Kind(
                "target SWA",
                "target L0..39 SWA groups to be non-prefix-cacheable and "
                "separate from draft SWA",
                _suffixes(target_swa, not_plain_swa, is_draft_swa),
                expected=target_swa,
                missing="target SWA layers",
            ),
            _Kind(
                "draft SWA",
                "DSpark draft SWA groups to be non-prefix-cacheable and "
                "separate from target SWA",
                lambda g: (
                    set()
                    if not_plain_swa(g)
                    else {name for name in g.layer_names if is_draft_swa(name)}
                ),
            ),
            ring_kind,
        ),
        "global KV, target SWA, draft SWA, and encoder compressor rings to "
        "stay in separate KV cache groups.",
        reject_boundary_cache=True,
    )
    if expect_draft_swa and not seen[2]:
        raise ValueError(
            f"{flag} with DSpark speculative decoding is missing required "
            "draft SWA KV cache groups."
        )
