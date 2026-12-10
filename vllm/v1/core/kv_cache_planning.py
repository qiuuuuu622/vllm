# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache planning: grouping, sizing, and memory-fit logic."""

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from functools import reduce
from typing import TYPE_CHECKING, Any

from vllm import envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_utils import format_gib
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_config_builder import (
    KVCacheConfigBuilder,
    get_kv_cache_config_builder,
)
from vllm.v1.core.kv_cache_utils import (
    _kv_cache_device_name,
    update_kv_cache_capacity,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.layout import (
    get_hisparse_host_pool_bytes,
    get_hisparse_kv_cache_config,
    get_hisparse_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheStage,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    compute_layout_strides,
)

if TYPE_CHECKING:
    from vllm.v1.worker.worker_base import CompilationTimes


logger = init_logger(__name__)


# Auto-fit warns when it reduces max_model_len below this many tokens, since
# common requests may not fit.
AUTO_FIT_SHORT_MAX_MODEL_LEN = 8192


def _more_kv_cache_memory_hint(
    vllm_config: VllmConfig, after_warmup: bool = False
) -> str:
    """How the user can make room for the KV cache, for error messages.
    after_warmup: the KV cache was sized after CUDA graph capture and warmup."""
    cache_config = vllm_config.cache_config
    if cache_config.enable_extensible_kv_cache:
        used_by = "the model and its activations"
        graphs_hint = ""
        if after_warmup:
            used_by = "the model, its activations, CUDA graphs and warmup"
            graphs_hint = (
                " CUDA graphs take less with fewer or smaller capture sizes in "
                "the compilation config."
            )
        utilization = cache_config.resolved_gpu_memory_utilization
        if utilization < 1.0:
            return (
                f"The KV cache gets what is left after {used_by} within "
                f"`gpu_memory_utilization`={utilization}; increase it (with the "
                "extensible KV cache it defaults to 1.0) or decrease "
                f"`max_model_len` or `max_num_seqs`.{graphs_hint}"
            )
        return (
            "The extensible KV cache already takes all device memory left after "
            f"{used_by}; decrease `max_model_len` or `max_num_seqs`, or the "
            f"model needs a device with more memory.{graphs_hint}"
        )
    return (
        "Try increasing `gpu_memory_utilization` when initializing the engine "
        "(this flag also controls CPU memory reservation on the CPU backend, "
        "despite its name)."
    )


def _check_enough_kv_cache_memory(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    available_memory: int,
    after_warmup: bool = False,
) -> None:
    hint = _more_kv_cache_memory_hint(vllm_config, after_warmup=after_warmup)
    if available_memory <= 0:
        raise ValueError(
            f"No available memory for the cache blocks. {hint} "
            "See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ "
            "for more details."
        )

    needed_memory = _max_memory_usage_bytes_from_groups(
        builder, vllm_config, kv_cache_groups
    )

    if needed_memory > available_memory:
        estimated_max_len = _estimate_max_model_len_from_groups(
            builder, vllm_config, kv_cache_groups, available_memory
        )
        estimated_msg = ""
        if estimated_max_len > 0:
            estimated_msg = (
                "Based on the available memory, "
                f"the estimated maximum model length is {estimated_max_len}. "
            )

        raise ValueError(
            f"To serve at least one request with the model's max seq len "
            f"({vllm_config.model_config.max_model_len}), "
            f"({format_gib(needed_memory)} GiB KV "
            f"cache is needed, which is larger than the available KV cache "
            f"memory ({format_gib(available_memory)} GiB). {estimated_msg}"
            f"{hint} Decreasing `max_model_len` also reduces what is needed. "
            f"See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ "
            f"for more details."
        )


def can_share_block_table(layer_configs: dict[str, KVCacheLayerConfig]) -> bool:
    """Whether the layers can form one KV cache group: one manager policy, block
    size and DCP sharding, with layouts the manager accepts side by side."""
    first = next(iter(layer_configs.values()))
    specs = [lc.spec for lc in layer_configs.values()]
    return (
        all(lc.manager_config == first.manager_config for lc in layer_configs.values())
        and len({(spec.block_size, spec.dcp_sharded) for spec in specs}) == 1
        and first.manager_cls.can_share_block_table(specs)
    )


def _bucket_layers(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[dict[str, KVCacheLayerConfig]]:
    """Greedily bucket layers that can share a block table, in layer order."""
    buckets: list[dict[str, KVCacheLayerConfig]] = []
    for name, layer_config in layer_configs.items():
        for bucket in buckets:
            if can_share_block_table({**bucket, name: layer_config}):
                bucket[name] = layer_config
                break
        else:
            buckets.append({name: layer_config})
    return buckets


def is_decoupled_ssm_kv_pages(vllm_config: VllmConfig) -> bool:
    """Whether hybrid models allocate a dedicated fixed-size SSM state pool
    decoupled from fine-grained attention KV cache pages."""
    cache_config = getattr(vllm_config, "cache_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    attention_config = getattr(vllm_config, "attention_config", None)
    if cache_config is None:
        return False
    if scheduler_config is not None and getattr(
        scheduler_config, "disable_hybrid_kv_cache_manager", False
    ):
        return False
    if (
        attention_config is not None
        and getattr(attention_config, "hisparse_config", None) is not None
    ):
        return False
    return bool(
        getattr(cache_config, "decouple_ssm_kv_pages", False)
        or envs.VLLM_DECOUPLE_SSM_KV_PAGES
    )


def _has_decoupled_ssm_groups(kv_cache_groups: Sequence[KVCacheGroup]) -> bool:
    return any(group.ssm_state_pool for group in kv_cache_groups)


def _primary_device_groups(
    kv_cache_groups: Sequence[KVCacheGroup],
) -> list[KVCacheGroup]:
    return [
        group
        for group in kv_cache_groups
        if not group.host_resident and not group.ssm_state_pool
    ]


def _ssm_pool_groups(
    kv_cache_groups: Sequence[KVCacheGroup],
) -> list[KVCacheGroup]:
    return [
        group
        for group in kv_cache_groups
        if not group.host_resident and group.ssm_state_pool
    ]


def _pool_bytes_per_block(
    vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]
) -> int:
    """Bytes consumed by one block in the worker's shared device KV cache pool."""
    primary_groups = [
        group
        for group in _primary_device_groups(kv_cache_groups)
        if group.kv_cache_specs
    ]
    if not primary_groups:
        return 0
    return _get_kv_cache_bytes_per_block(
        primary_groups,
        vllm_config.cache_config.get_resolved_kv_cache_layout(),
    )


def _ssm_pool_bytes_per_block(
    vllm_config: VllmConfig, kv_cache_groups: Sequence[KVCacheGroup]
) -> int:
    """Bytes consumed by one state slot in the decoupled SSM state pool."""
    ssm_groups = [
        group for group in _ssm_pool_groups(kv_cache_groups) if group.kv_cache_specs
    ]
    if not ssm_groups:
        return 0
    return _get_kv_cache_bytes_per_block(
        ssm_groups,
        vllm_config.cache_config.get_resolved_kv_cache_layout(),
    )


def _resolve_ssm_checkpoint_slots(vllm_config: VllmConfig, max_num_seqs: int) -> int:
    cache_config = vllm_config.cache_config
    explicit = getattr(cache_config, "ssm_state_pool_checkpoint_slots", None)
    if explicit is not None:
        return explicit
    if getattr(cache_config, "enable_prefix_caching", False):
        return max_num_seqs
    return 0


def _desired_ssm_num_blocks(
    vllm_config: VllmConfig, ssm_groups: Sequence[KVCacheGroup]
) -> tuple[int, int]:
    """Return `(min_ssm_blocks, desired_ssm_blocks)` including the null slot."""
    ssm_blocks_per_req = sum(
        group.max_allocated_blocks_per_request(vllm_config) for group in ssm_groups
    )
    min_ssm_blocks = 1 + ssm_blocks_per_req
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    max_num_seqs = max(1, getattr(scheduler_config, "max_num_seqs", 1))
    checkpoint_slots = _resolve_ssm_checkpoint_slots(vllm_config, max_num_seqs)
    desired_ssm_blocks = 1 + max_num_seqs * ssm_blocks_per_req + checkpoint_slots
    return min_ssm_blocks, max(min_ssm_blocks, desired_ssm_blocks)


# Upper share of total KV memory automatically devoted to the decoupled SSM
# state pool when sizing for short-sequence concurrency and checkpoints. Keeps
# compact-memory configs (e.g. PP2xTP2 prefill with large max_num_seqs) from
# starving primary MLA KV pages while still guaranteeing equilibrium
# full-context concurrency and letting large-KV deployments allocate their full
# desired SSM slot count.
_MAX_DECOUPLED_SSM_MEMORY_FRACTION = 0.35


def _plan_decoupled_ssm_pool_blocks(
    vllm_config: VllmConfig,
    kv_cache_groups: Sequence[KVCacheGroup],
    available_memory: int,
) -> tuple[int, int]:
    """Split `available_memory` between the fixed-size SSM state pool and
    the fine-grained attention KV cache pool.

    Returns `(attn_num_blocks, ssm_num_blocks)`.
    """
    primary_groups = _primary_device_groups(kv_cache_groups)
    ssm_groups = _ssm_pool_groups(kv_cache_groups)
    assert ssm_groups
    attn_bytes_per_block = _pool_bytes_per_block(vllm_config, list(kv_cache_groups))
    ssm_bytes_per_block = _ssm_pool_bytes_per_block(vllm_config, kv_cache_groups)
    min_ssm_blocks, desired_ssm_blocks = _desired_ssm_num_blocks(
        vllm_config, ssm_groups
    )
    min_attn_blocks = 1 + sum(
        group.max_allocated_blocks_per_request(vllm_config) for group in primary_groups
    )
    min_attn_bytes = min_attn_blocks * attn_bytes_per_block

    if ssm_bytes_per_block == 0:
        ssm_num_blocks = desired_ssm_blocks
        remaining_memory = available_memory
    else:
        usable_mem = max(
            0, available_memory - attn_bytes_per_block - ssm_bytes_per_block
        )
        full_req_bytes = (min_attn_blocks - 1) * attn_bytes_per_block + (
            min_ssm_blocks - 1
        ) * ssm_bytes_per_block
        if full_req_bytes > 0 and usable_mem > 0:
            eq_ssm_blocks = 1 + (usable_mem * (min_ssm_blocks - 1)) // full_req_bytes
        else:
            eq_ssm_blocks = min_ssm_blocks
        fraction_ssm_blocks = (
            int(available_memory * _MAX_DECOUPLED_SSM_MEMORY_FRACTION)
            // ssm_bytes_per_block
        )
        budgeted_ssm_blocks = max(min_ssm_blocks, eq_ssm_blocks, fraction_ssm_blocks)
        max_ssm_blocks = (
            (available_memory - min_attn_bytes) // ssm_bytes_per_block
            if available_memory > min_attn_bytes
            else min_ssm_blocks
        )
        fraction = getattr(
            vllm_config.cache_config, "ssm_state_pool_memory_fraction", None
        )
        if fraction is not None:
            # An explicit share replaces the concurrency-based sizing.
            desired_ssm_blocks = budgeted_ssm_blocks = (
                int(available_memory * fraction) // ssm_bytes_per_block
            )
        ssm_num_blocks = max(
            min_ssm_blocks,
            min(desired_ssm_blocks, max_ssm_blocks, budgeted_ssm_blocks),
        )
        remaining_memory = max(
            0, available_memory - ssm_num_blocks * ssm_bytes_per_block
        )

    if attn_bytes_per_block == 0:
        attn_num_blocks = max(min_attn_blocks, 1)
    else:
        attn_num_blocks = remaining_memory // attn_bytes_per_block
    if (override := vllm_config.cache_config.num_gpu_blocks_override) is not None:
        attn_num_blocks = override
    return attn_num_blocks, ssm_num_blocks


def _pool_bytes_per_block_from_builder(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Bytes consumed by one block in the worker's device KV cache pool.

    Core places one block with the builder and reads the size of its single
    device backing. A placement with several device allocations declares the
    value through `KVCacheConfigBuilder._get_pool_bytes_per_block`. HiSparse
    keeps the pure computation, since probing its placement would check the host
    pool against `max_model_len` before auto-fit shortens it.
    """
    if not kv_cache_groups:
        return 0
    if vllm_config.attention_config.hisparse_config is not None:
        return _pool_bytes_per_block(vllm_config, kv_cache_groups)
    if _has_decoupled_ssm_groups(kv_cache_groups):
        return _pool_bytes_per_block(vllm_config, kv_cache_groups)
    pool_bytes = builder._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
    if pool_bytes is not None:
        return pool_bytes
    probe = builder.get_kv_cache_config_from_groups(
        vllm_config, kv_cache_groups, num_blocks=1
    )
    backing_sizes = {
        tensor.size
        for tensor in probe.kv_cache_tensors
        if not tensor.host_resident and not tensor.ssm_state_pool
    }
    if len(backing_sizes) != 1:
        raise ValueError(
            "KV cache tensors must share one device backing allocation, but got "
            f"sizes {sorted(backing_sizes)}. Override "
            "KVCacheConfigBuilder._get_pool_bytes_per_block() for placements "
            "with several device allocations."
        )
    return backing_sizes.pop()


def _null_block_reserve_bytes(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Bytes held back for permanent null block(s) across device pools."""
    if not kv_cache_groups:
        return 0
    reserve = _pool_bytes_per_block_from_builder(builder, vllm_config, kv_cache_groups)
    if _has_decoupled_ssm_groups(kv_cache_groups):
        reserve += _ssm_pool_bytes_per_block(vllm_config, kv_cache_groups)
    return reserve


def unify_kv_cache_spec_page_size(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> dict[str, KVCacheLayerConfig]:
    """Unify the page size of the given KVCacheSpec. If the page size of all layers
    are the same, return the original KVCacheSpec. If not same, unify the page
    size by increasing the block size of layers with smaller page size. Two
    cases cannot be unified by block size alone and pad their physical page to
    the maximum instead: Mamba layers, whose page size comes from state shapes
    and is independent of block size; and non-MLA attention layers whose page
    does not evenly divide the maximum (the padded page is read through a
    strided view). MLA is excluded because sparse MLA indexes the cache in
    whole token rows (see `flat_kv_row_view`), so its block stride can only
    be padded by its own row-aligned `alignment`, not to an arbitrary page
    size. Raise NotImplementedError if failed to unify the page size;
    `get_kv_cache_groups` catches it to try the full-allocation fallback
    (e.g. MLA next to an incompatible sliding-window draft).

    Args:
        layer_configs: The KV cache config of each attention layer in the model

    Returns:
        The updated KVCacheSpec with the same page_size_bytes.

    """
    page_sizes = {layer.spec.page_size_bytes for layer in layer_configs.values()}
    if len(page_sizes) <= 1:
        # All layers have the same page size, no need to unify.
        return layer_configs

    max_page_size = max(page_sizes)
    new_layer_configs = {}
    for layer_name, layer_config in layer_configs.items():
        layer_spec = layer_config.spec
        if layer_spec.page_size_bytes == max_page_size:
            new_layer_configs[layer_name] = layer_config
            continue
        if isinstance(layer_spec, MambaSpec):
            # MambaSpec's page size is determined by its state shapes and does
            # not scale with block_size, so pad the page instead. This is the
            # same padding mechanism the platform uses to align Mamba pages
            # with the main model's attention page size; it is needed here
            # when another layer (e.g. from a draft model) has a larger page
            # than the already-aligned Mamba page.
            new_spec: KVCacheSpec = replace(layer_spec, page_size_padded=max_page_size)
        elif isinstance(layer_spec, AttentionSpec) and not isinstance(
            layer_spec, MLAAttentionSpec
        ):
            # Re-evaluate from the unpadded page first so prior page_size_padded
            # alignment neither blocks integer scaling nor amplifies waste.
            unpadded_page_size = layer_spec.unpadded_page_size_bytes
            if max_page_size % unpadded_page_size == 0:
                ratio = max_page_size // unpadded_page_size
                new_spec = replace(
                    layer_spec,
                    block_size=layer_spec.block_size * ratio,
                    page_size_padded=None,
                )
            elif max_page_size % layer_spec.page_size_bytes == 0:
                ratio = max_page_size // layer_spec.page_size_bytes
                new_spec = replace(
                    layer_spec,
                    block_size=layer_spec.block_size * ratio,
                    page_size_padded=max_page_size,
                )
            else:
                new_spec = replace(layer_spec, page_size_padded=max_page_size)
        else:
            layer_page_size = layer_spec.page_size_bytes
            if max_page_size % layer_page_size == 0:
                ratio = max_page_size // layer_page_size
                new_spec = replace(layer_spec, block_size=layer_spec.block_size * ratio)
            else:
                raise NotImplementedError(
                    f"Layer {layer_name}: page size is not divisible by the "
                    "maximum page size and cannot be padded. Padding is only "
                    "supported for non-MLA attention layers."
                )
        assert new_spec.page_size_bytes == max_page_size
        new_layer_configs[layer_name] = replace(layer_config, spec=new_spec)
    return new_layer_configs


def _get_kv_cache_groups_uniform_page_size(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Generates the KV cache groups for hybrid models with multiple
    attention types but still with a uniform page size (physical memory per
    block per layer) for all layers.

    Detailed explanation about kv cache management of hybrid models:
    The layers in the models are repeated with some patterns, e.g., a model
    with 10 full attention layers and 20 sliding window attention layers can be
    regarded as repeating the pattern (1 * full, 2 * sw) 10 times.
    The KVCacheManager allocates different block tables for each of the 3 layers
    in the pattern, and repeats each of them 10 times to generate the
    block_table for the 30 layers in the model.
    Therefore, we can group the layers in the model into 3 kv_cache_groups, each
    of which contains 10 layers in the model.
    The KVCacheManager allocates the block_table for each group based on its
    kv_cache spec, and the model runner applies the block table to each layer
    in the group.
    For example:
    1. A model only uses full attention. The pattern is
    (num_hidden_layers * full), so there is only one group and the block table
    is shared by all layers.
    2. A model with 10 full attention layers and 20 sliding window
    attention layers. There are 3 layers in the pattern (1 * full, 2 * sw), so
    there are 3 kv_cache_groups, each of which represents 10 layers.

    To simplify the implementation, we make the following assumptions:
    1. Physical memory per block: Must be the same across all KV cache groups.
    Breaking this assumption is non-trivial due to memory fragmentation concerns
    when allocating blocks of different sizes.
    2. Tokens per block (block_size): Currently, we directly use
    `CacheConfig.block_size` for all layers. It can be extended to vary by KV
    cache group, but within each KV cache group, all layers must share the same
    block size.
    3. Physical memory per token per layer: This property is decided by model
    config. Currently we only support models that have the same physical memory
    per token per layer for all layers. Can be relaxed with a simple extension,
    but still need to keep physical memory per block the same for all groups.
    4. Number of layers per group: Currently assumed the same for all layers.
    Can be relaxed with a simple extension, but still need to keep physical
    memory per block the same for all groups.
    5. Attention type within groups: All layers in a group must share the same
    attention type. One exception is that, when
    `--disable-hybrid-kv-cache-manager` is true, the single group for full
    attention layers may also include attention layers using sliding window or
    LLaMA 4 local attention. See `unify_hybrid_kv_cache_specs` for more details.
    6. Support for multiple attention types: The design for most components is
    general to an arbitrary number of attention types. But
    `find_longest_cache_hit` only supports one attention type or two
    types of full-attention plus exactly one another type. The general
    implementation of this function is feasible but we don't know how to
    implement it cleanly yet.

    As we assume tokens per block, physical memory per token per layer, and
    number of layers per group are the same now, we can ensure that physical
    memory per block is the same for all groups.

    Args:
        layer_configs: The KV cache config of each attention layer in the model
    Returns:
        The generated KVCacheGroups

    """
    # Group all layers that can share a block table.
    # E.g., 2 full attention layers and 3 sliding window attention layers,
    # -> (full.0, full.1), (sw.0, sw.1, sw.2).
    layer_buckets = [list(bucket) for bucket in _bucket_layers(layer_configs)]

    # Split each group into smaller groups, to make the number of layers in each
    # group identical. Add padding to the last group of each type if necessary.
    # E.g., (full.0, full.1), (sw.0, sw.1, sw.2)
    # split to 3 groups with 2 layers each:
    # (full.0, full.1), (sw.0, sw.2), (sw.1, padding).
    # FIXME(Chen): At the moment of writing this code (2025-06-02), all
    # open-source hybrid model follows a n:1 pattern between different attention
    # types (e.g., Gemma3 5:1 between sw and full, LLaMA4 3:1 between local and
    # full), so we can use the "1" in the n:1 pattern as the group size, which
    # is the minimum number of layers among all attention types. Need a better
    # strategy if we want to support more complex patterns (e.g., 20 full + 30
    # sw, where the group size should be 10).
    # Size groups without draft-only sliding-window buckets (e.g. a tail-only
    # DFlash/DSpark drafter): a small one would shrink the group size and pad
    # the target's full-attention layers, costing KV memory on every token,
    # while padding it costs only its window. Other draft-only buckets (e.g.
    # MQA drafters) are unbounded, so they still count.
    def _is_windowed_draft_bucket(layers: list[str]) -> bool:
        return all(layer_configs[n].is_draft for n in layers) and issubclass(
            layer_configs[layers[0]].manager_cls, SlidingWindowManager
        )

    sizing_buckets = [
        layers for layers in layer_buckets if not _is_windowed_draft_bucket(layers)
    ] or layer_buckets
    min_num_layers = min(len(layers) for layers in sizing_buckets)
    group_size = min_num_layers
    max_num_layers = max(len(layers) for layers in sizing_buckets)
    if max_num_layers < min_num_layers * 1.5:
        # If the number of layers is not much larger than the minimum number of
        # layers, use the maximum number of layers as the group size to avoid
        # too many padding layers. A typical example is gpt-oss-20b + eagle,
        # with 12 sw + 13 full. We pad it to (13 sw, 13 full) instead of
        # (12 sw, 24 full). 1.5 is a heuristic to avoid too many padding
        # layers while accommodating speculative decoding drafters that add
        # extra layers to one attention type.
        group_size = max_num_layers
    grouped_layers = []
    for layers in layer_buckets:
        num_padding_layers = group_size - len(layers) % group_size
        if num_padding_layers != group_size:
            logger.warning(
                "Add %d padding layers, may waste at most %.2f%% KV cache memory",  # noqa
                num_padding_layers,
                num_padding_layers / len(layers) * 100,
            )
        num_groups = cdiv(len(layers), group_size)
        # In PP case, say if we have
        # - stage 0: full.0, sw.0, sw.1
        # - stage 1: full.1, sw.2, sw.3
        # We should have 3 groups: (full.0, full.1), (sw.0, sw.2), (sw.1, sw.3)
        # It can't be (full.0, full.1), (sw.0, sw.1), (sw.2, sw.3) because
        # the 3 groups in stage 0 will be (full.0), (sw.0, sw.1), (empty group)
        # and it will be padded to (full.0, padding), (sw.0, sw.1),
        # (padding, padding) to ensure the number of layers in each group is
        # the same and will cause memory waste.
        # To avoid this, we assign layers[i::num_groups] to the i-th group
        # instead of layers[i * group_size: (i + 1) * group_size]
        for i in range(num_groups):
            grouped_layers.append(layers[i::num_groups])
    return [
        KVCacheGroup.from_layers({name: layer_configs[name] for name in names})
        for names in grouped_layers
    ]


def _get_layer_block_stride(spec: KVCacheSpec) -> int:
    """A layer-outer block stride: the page padded to its alignment."""
    return round_up(spec.page_size_bytes, spec.get_block_stride_alignment())


def _get_kv_cache_bytes_per_block(
    kv_cache_groups: list[KVCacheGroup], layout: KVCacheLayout
) -> int:
    """Return the largest cache group's bytes per block."""
    if not layout.is_block_outermost:
        # Each layer's block stride is its own padded page.
        return max(
            sum(_get_layer_block_stride(spec) for spec in group.kv_cache_specs.values())
            for group in kv_cache_groups
        )
    bytes_per_block = max(group.page_size_bytes for group in kv_cache_groups)
    assert bytes_per_block > 0
    alignments = [
        spec.get_block_stride_alignment()
        for group in kv_cache_groups
        for spec in group.kv_cache_specs.values()
    ]
    return round_up(bytes_per_block, math.lcm(*alignments))


def _group_layers_by_spec(group: KVCacheGroup) -> dict[KVCacheSpec, list[str]]:
    """The group's layers by spec, in the order its spec regions are placed.

    Layers with the same spec are placed together, in order of first appearance.
    `get_kv_cache_config_from_groups` places the regions in this order, and
    `_overlaid_layers_match` checks the overlaid layers in it.
    """
    layers_by_spec: defaultdict[KVCacheSpec, list[str]] = defaultdict(list)
    for layer_name, spec in group.kv_cache_specs.items():
        layers_by_spec[spec].append(layer_name)
    return layers_by_spec


def _overlaid_layers_match(kv_cache_groups: list[KVCacheGroup]) -> bool:
    """Whether the groups can overlay each other in a layer-compact layout.

    In a layer-compact layout, each layer of a group gets a region of its own.
    The regions of every group start at byte 0 and follow one another. So the
    i-th layer of a group shares its region with the i-th layer of every other
    group. A block belongs to one group at a time, so this is safe if the layers
    that share a region have the same block stride.

    For example, with block strides P and p:

        [P, P, p, p] and [P, P]      match
        [P, P, p, p] and [P, P, P]   do not match: the third region is p or P
    """
    strides_per_group = [
        [
            _get_layer_block_stride(spec)
            for spec, layer_names in _group_layers_by_spec(group).items()
            for _ in layer_names
        ]
        for group in kv_cache_groups
    ]
    longest = max(strides_per_group, key=len, default=[])
    return all(strides == longest[: len(strides)] for strides in strides_per_group)


def validate_kv_cache_layout(
    layout: KVCacheLayout,
    kv_cache_groups: list[KVCacheGroup],
) -> None:
    """Validate that the resolved layout can express this model's packing.

    The layout was chosen once in the engine core from the backends' supported
    sets; a backend whose model packs pages side by side (e.g. the DeepSeek-V4
    indexer) declares block-outermost layouts there, so an inexpressible
    layout reaching this point is an error.
    """
    page_sizes = {
        spec.page_size_bytes
        for group in kv_cache_groups
        for spec in group.kv_cache_specs.values()
    }
    if len(page_sizes) == 1:
        # A rectangular layer dim exists; every layout can express it.
        return

    # Mixed page sizes need each page to be one contiguous chunk inside its block
    # (a block-compact layout). A layer-compact layout also overlays the groups,
    # so the layers that it overlays must have the same block stride.
    if not layout.is_block_compact or (
        layout.is_layer_compact and not _overlaid_layers_match(kv_cache_groups)
    ):
        raise ValueError(
            f"KV cache layout {layout.name} cannot express this model's "
            f"mixed page sizes ({sorted(page_sizes)}); a backend should "
            "declare block-outermost supported layouts (e.g. BLHNC), or "
            "set VLLM_KV_CACHE_LAYOUT=BLHNC."
        )


def _build_pool_kv_cache_tensors(
    kv_cache_groups: Sequence[KVCacheGroup],
    num_blocks: int,
    layout: KVCacheLayout,
    *,
    ssm_state_pool: bool = False,
) -> list[KVCacheTensor]:
    """Materialize KVCacheTensors for one device backing pool."""
    active_groups = [group for group in kv_cache_groups if group.kv_cache_specs]
    if not active_groups:
        return []
    validate_kv_cache_layout(layout, active_groups)
    bytes_per_block = _get_kv_cache_bytes_per_block(active_groups, layout)
    interleaved_block_stride = bytes_per_block if layout.is_block_outermost else None
    size = bytes_per_block * num_blocks

    # Groups alias from byte 0. Spec regions are laid out differently:
    #
    # block-outer (the same packing repeats for every block):
    # group 0: | blk 0 [ A | B  | pad ] | blk 1 [ A | B  | pad ] | ...
    # group 1: | blk 0 [  C  |    D   ] | blk 1 [  C  |    D   ] | ...
    #          |<--- bytes_per_block -->|
    #
    # layer-outer (overlaid layers must have equal block strides):
    # group 0: | A [ blk 0 | blk 1 | ... ] | B [ blk 0 | blk 1 | ... ] |
    # group 1: | C [ blk 0 | blk 1 | ... ] | D [ blk 0 | blk 1 | ... ] |

    kv_cache_tensors = []
    for group in active_groups:
        byte_offset = 0
        for spec, layer_names in _group_layers_by_spec(group).items():
            block_stride = interleaved_block_stride
            padded_page = _get_layer_block_stride(spec)
            if block_stride is None and padded_page != spec.page_size_bytes:
                assert layout.is_block_compact, f"{layout.name} cannot pad pages"
                block_stride = padded_page
            layer_stride, block_stride, _, _, _ = compute_layout_strides(
                spec,
                num_blocks,
                len(layer_names),
                layout,
                fixed_strides=(None, block_stride, None, None, None),
            )
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=size,
                    layers=layer_names,
                    layer_stride=layer_stride,
                    block_stride=block_stride,
                    offset=byte_offset,
                    ssm_state_pool=ssm_state_pool,
                )
            )
            # Block-outer layers share each block; layer-outer ones own regions.
            byte_offset += len(layer_names) * (
                spec.page_size_bytes if layout.is_block_outermost else layer_stride
            )
    return kv_cache_tensors


def _build_decoupled_ssm_kv_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    attn_num_blocks: int,
    ssm_num_blocks: int,
) -> KVCacheConfig:
    """Materialize a dual-pool KVCacheConfig with separate attention and SSM
    device backing allocations."""
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    primary_groups = _primary_device_groups(kv_cache_groups)
    ssm_groups = _ssm_pool_groups(kv_cache_groups)
    kv_cache_tensors = _build_pool_kv_cache_tensors(
        primary_groups, attn_num_blocks, layout, ssm_state_pool=False
    ) + _build_pool_kv_cache_tensors(
        ssm_groups, ssm_num_blocks, layout, ssm_state_pool=True
    )
    return KVCacheConfig(
        num_blocks=attn_num_blocks,
        ssm_num_blocks=ssm_num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
    )


def get_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Materialize KV cache tensors for `kv_cache_groups` and exactly
    `num_blocks` blocks."""
    if len(kv_cache_groups) == 0:
        # Attention free models do not have KV cache.
        # Return num_blocks=1 as BlockPool always needs a null_block.
        return KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[],
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )

    if vllm_config.attention_config.hisparse_config is not None:
        host_budget = get_hisparse_host_pool_bytes(vllm_config)
        return get_hisparse_kv_cache_config(
            vllm_config, kv_cache_groups, num_blocks, host_budget
        )

    if _has_decoupled_ssm_groups(kv_cache_groups):
        _, ssm_num_blocks = _desired_ssm_num_blocks(
            vllm_config, _ssm_pool_groups(kv_cache_groups)
        )
        return _build_decoupled_ssm_kv_cache_config(
            vllm_config, kv_cache_groups, num_blocks, ssm_num_blocks
        )

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    kv_cache_tensors = _build_pool_kv_cache_tensors(
        kv_cache_groups, num_blocks, layout, ssm_state_pool=False
    )

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
    )


def _is_local_attention(layer_config: KVCacheLayerConfig) -> bool:
    return issubclass(
        layer_config.manager_cls, (SlidingWindowManager, ChunkedLocalAttentionManager)
    )


def _promote_local_kv_cache_specs(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> dict[str, KVCacheLayerConfig]:
    """Use full-attention allocation for local-attention cache specs.

    The returned specs affect KV cache management only. Attention modules keep
    their original sliding-window or chunked-local compute behavior.

    Promoted layers also take the full-attention block size when there is
    exactly one, so they can share its block table, and their page padding is
    raised to cover the resized page (#48776).
    """
    promoted_specs = layer_configs.copy()

    if can_share_block_table(promoted_specs):
        return promoted_specs

    full_block_sizes = {
        lc.spec.block_size
        for lc in promoted_specs.values()
        if issubclass(lc.manager_cls, FullAttentionManager)
    }
    has_local_attention = any(_is_local_attention(lc) for lc in promoted_specs.values())
    full_attention_block_size = (
        next(iter(full_block_sizes)) if len(full_block_sizes) == 1 else None
    )

    if full_block_sizes and has_local_attention:
        for layer_name, layer_config in layer_configs.items():
            if not _is_local_attention(layer_config):
                continue
            spec = layer_config.spec
            assert isinstance(spec, AttentionSpec)
            promoted_spec = replace(
                spec, block_size=full_attention_block_size or spec.block_size
            )
            if spec.page_size_padded is not None:
                promoted_spec = replace(
                    promoted_spec,
                    page_size_padded=max(
                        spec.page_size_padded, promoted_spec.unpadded_page_size_bytes
                    ),
                )
            # Full allocation holds blocks for all tokens and never frees below
            # the window, so the window, trailing-edge extension and replay
            # bound are dropped.
            promoted_specs[layer_name] = replace(
                layer_config,
                manager_config=FullAttentionManager.config(),
                spec=promoted_spec,
            )

    if not can_share_block_table(promoted_specs):
        raise ValueError("Failed to promote local KV cache specs to one unified type.")

    return promoted_specs


def _try_get_full_allocation_fallback_groups(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup] | None:
    """Try a supported full-allocation fallback for local-attention layers.

    Full attention is never worse here: without a common page size, a separate
    sliding-window group still pays for every layer's page on each block ID, so
    freeing out-of-window blocks saves no memory.
    """
    if any(isinstance(lc.spec, HiddenStateCacheSpec) for lc in layer_configs.values()):
        return None
    if any(
        issubclass(lc.manager_cls, ChunkedLocalAttentionManager)
        for lc in layer_configs.values()
    ):
        return None

    has_mla = any(
        isinstance(lc.spec, MLAAttentionSpec) for lc in layer_configs.values()
    )
    has_swa = any(
        issubclass(lc.manager_cls, SlidingWindowManager)
        for lc in layer_configs.values()
    )
    if not (has_mla and has_swa):
        return None

    try:
        promoted_specs = _promote_local_kv_cache_specs(layer_configs)
    except ValueError:
        return None
    logger.warning(
        "KV cache page sizes cannot be unified; treating sliding-window "
        "layers as full attention for cache allocation. Sliding-window "
        "attention compute is unchanged."
    )
    return [KVCacheGroup.from_layers(promoted_specs)]


def unify_hybrid_kv_cache_specs(layer_configs: dict[str, KVCacheLayerConfig]):
    """This function tries to convert the KV cache specs to one type if the model
    is a hybrid model with multiple type of KV cache. It will convert all
    local-attention layers to full attention if both types are present.

    Args:
        layer_configs: The KV cache config of each attention layer in the model

    """
    groups: defaultdict[bool, dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    for name, layer_config in layer_configs.items():
        spec = layer_config.spec
        replicated = isinstance(spec, AttentionSpec) and not spec.dcp_sharded
        groups[replicated][name] = layer_config
    for specs in groups.values():
        promoted_specs = _promote_local_kv_cache_specs(specs)
        if promoted_specs == specs:
            continue
        logger.warning(
            "Hybrid KV cache manager is disabled for this hybrid model, "
            "This means we do not enable any optimizations for saving KV cache "
            "memory (e.g., dropping the KV cache outside the sliding window). "
            "The compute of layers like sliding window is still saved."
        )
        layer_configs.update(promoted_specs)


def _approximate_gcd(values: Sequence[int], *, lower_bound: int | None = None) -> int:
    """Pick a chunk size that minimizes total upward padding.

    Each x is rounded up to a multiple of d:

      x -> ceil(x / d) * d

    Total padding is:

      pad(d) = sum_i (ceil(x_i / d) * d - x_i)

    We brute-force d in [lower_bound, max(values)] (fine for small lists / small
    maxima) and return the d with minimum padding. Ties prefer larger d.
    """
    if not values:
        raise ValueError("values must be non-empty")
    if any(x <= 0 for x in values):
        raise ValueError(f"values must be positive, got: {list(values)!r}")

    min_d = max(1, lower_bound if lower_bound is not None else 1)
    max_d = max(values)
    if min_d > max_d:
        return min_d

    best_d = min_d
    best_pad: int | None = None
    for d in range(min_d, max_d + 1):
        pad = sum((d - (x % d)) % d for x in values)
        if best_pad is None or pad < best_pad or (pad == best_pad and d > best_d):
            best_pad = pad
            best_d = d

    return best_d


def _get_packed_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup] | None:
    """Group mixed-page-size layers for contiguous block-outermost packing.

    Greedily buckets layers that can share a block table. Buckets with equal layer
    counts per page size are treated as a repeating layer pattern (one layer
    per page size) and split into groups covering the same number of pattern
    repeats (picked by `_approximate_gcd` to minimize padding), so all
    groups pack into the same per-block layout. Mamba buckets are additionally
    split to fit the block the attention buckets already need.
    Returns None when the layout is not block-outermost or all layers already
    share one page size.
    """
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    page_sizes = {lc.spec.page_size_bytes for lc in layer_configs.values()}
    if not layout.is_block_outermost or len(page_sizes) <= 1:
        return None

    bucketed = []
    for bucket in _bucket_layers(layer_configs):
        bucket_group = KVCacheGroup.from_layers(bucket)
        page_size_layers: dict[int, list[str]] = defaultdict(list)
        for layer_name, layer_config in bucket.items():
            page_size_layers[layer_config.spec.page_size_bytes].append(layer_name)
        # Only 1:1 patterns (one layer of each page size per repeat) are
        # supported; counts sharing a gcd > 1 (e.g. 2:1) could in principle
        # repeat too, but such buckets are emitted whole instead.
        balanced = len(set(map(len, page_size_layers.values()))) == 1
        bucketed.append((bucket_group, page_size_layers, balanced))

    def repeats_in(page_size_layers: dict[int, list[str]]) -> int:
        """Repeats of the layer pattern, for a balanced bucket."""
        return len(next(iter(page_size_layers.values())))

    # Balanced buckets that mix page sizes must stay whole, so the largest one
    # sets a floor on the repeats per group; larger single-size buckets are
    # split down toward it. No such bucket means nothing needs packing.
    min_repeats_per_group = max(
        (
            repeats_in(page_size_layers)
            for _, page_size_layers, balanced in bucketed
            if balanced and len(page_size_layers) > 1
        ),
        default=0,
    )
    repeats_per_group = (
        _approximate_gcd(
            [
                repeats_in(page_size_layers)
                for _, page_size_layers, balanced in bucketed
                if balanced
            ],
            lower_bound=min_repeats_per_group,
        )
        if min_repeats_per_group
        else None
    )

    def num_groups_for(page_size_layers: dict[int, list[str]], balanced: bool) -> int:
        if balanced and repeats_per_group is not None:
            return cdiv(repeats_in(page_size_layers), repeats_per_group)
        return 1

    def widest_group_bytes(page_size_layers: dict[int, list[str]], n: int) -> int:
        """Page bytes of the largest of the n groups a bucket splits into."""
        return sum(
            cdiv(len(names), n) * page for page, names in page_size_layers.items()
        )

    # Bytes a block must hold however the state buckets end up split: mamba,
    # circular-buffer and unsplit sliding-window buckets can go down to one
    # state per group, every other bucket's split is fixed by the repeat pattern.
    def is_state_bucket(spec: KVCacheGroup) -> bool:
        if issubclass(spec.manager_cls, (MambaManager, CircularBufferManager)):
            return True
        return repeats_per_group is None and issubclass(
            spec.manager_cls, SlidingWindowManager
        )

    anchor_bytes = max(
        (
            widest_group_bytes(
                page_size_layers,
                len(spec.kv_cache_specs)
                if is_state_bucket(spec)
                else num_groups_for(page_size_layers, balanced),
            )
            for spec, page_size_layers, balanced in bucketed
        ),
        default=0,
    )

    groups = []
    for spec, page_size_layers, balanced in bucketed:
        num_groups = num_groups_for(page_size_layers, balanced)
        # Cap a state group at the states a block already fits rather than let
        # it widen the block.
        if anchor_bytes and is_state_bucket(spec):
            state_page = next(iter(spec.kv_cache_specs.values())).page_size_bytes
            states_per_block = max(anchor_bytes // state_page, 1)
            num_groups = max(
                num_groups, cdiv(len(spec.kv_cache_specs), states_per_block)
            )
        if num_groups == 1:
            groups.append(spec)
            continue

        pattern_repeats = list(zip(*page_size_layers.values()))
        for i in range(num_groups):
            group_layer_names = [
                name for repeat in pattern_repeats[i::num_groups] for name in repeat
            ]
            groups.append(
                KVCacheGroup.from_layers(
                    {name: layer_configs[name] for name in group_layer_names}
                )
            )

    return groups


def _largest_divisor_at_most(value: int, limit: int) -> int:
    for candidate in range(min(value, limit), 0, -1):
        if value % candidate == 0:
            return candidate
    return 1


def _ensure_min_page_size(
    groups: list[KVCacheGroup],
    common_page: int,
    hidden_specs: dict[str, HiddenStateCacheSpec],
) -> tuple[list[KVCacheGroup], int]:
    """Scale up group block sizes so the common page is at least as large as
    the biggest hidden-state per-token cost.

    This protects the hidden state extraction feature, where we store hidden states in
    the KV cache, and return them to clients using a custom hidden state connector.

    Returns the (possibly scaled) groups and updated common page size.
    """
    max_per_token = max(
        spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
        for spec in hidden_specs.values()
    )
    if max_per_token <= common_page:
        return groups, common_page

    scale = cdiv(max_per_token, common_page)
    common_page *= scale
    scaled: list[KVCacheGroup] = []
    for g in groups:
        specs: dict[str, KVCacheSpec] = {}
        for name, s in g.kv_cache_specs.items():
            kw: dict[str, Any] = {"block_size": s.block_size * scale}
            if (
                isinstance(s, (AttentionSpec, MambaSpec))
                and s.page_size_padded is not None
            ):
                kw["page_size_padded"] = s.page_size_padded * scale
            specs[name] = replace(s, **kw)
        scaled.append(replace(g, kv_cache_specs=specs, block_size=g.block_size * scale))
    return scaled, common_page


def _get_coupled_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Group layers sharing one physical KV cache pool."""
    if can_share_block_table(layer_configs):
        # All layers need the same number of token slots (e.g., all layers are
        # full attention, or all layers are sliding window attention with the
        # same window size). Put all layers into one group.
        return [KVCacheGroup.from_layers(layer_configs)]
    # Hidden-state layers use their own block table and must not be absorbed
    # into a compatible attention bucket.
    hidden_specs = {
        k: v.spec
        for k, v in layer_configs.items()
        if isinstance(v.spec, HiddenStateCacheSpec)
    }
    filtered_spec = {
        k: v
        for k, v in layer_configs.items()
        if not isinstance(v.spec, HiddenStateCacheSpec)
    }

    if packed_groups := _get_packed_kv_cache_groups(vllm_config, filtered_spec):
        # Block-outermost blocks are strided by the widest group, so hidden
        # groups need no page alignment.
        packed_groups += [
            KVCacheGroup.from_layers({name: layer_configs[name]})
            for name in hidden_specs
        ]
        return packed_groups

    # Prefer preserving each layer's cache semantics. If physical pages cannot
    # be unified, try a supported allocation-only fallback before failing.
    try:
        filtered_spec = unify_kv_cache_spec_page_size(filtered_spec)
    except NotImplementedError:
        fallback_groups = _try_get_full_allocation_fallback_groups(layer_configs)
        if fallback_groups is None:
            raise
        return fallback_groups
    groups = _get_kv_cache_groups_uniform_page_size(filtered_spec)

    # Add hidden-state layers back with page aligned to the common page.
    if hidden_specs:
        page_sizes = {
            spec.page_size_bytes for g in groups for spec in g.kv_cache_specs.values()
        }
        assert len(page_sizes) == 1
        common_page = page_sizes.pop()
        # TP may shrink the common page below hidden-state per-token cost.
        groups, common_page = _ensure_min_page_size(groups, common_page, hidden_specs)
        group_block_size = math.gcd(*(g.block_size for g in groups))
        for name, spec in hidden_specs.items():
            per_token = spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
            max_block_size = max(common_page // per_token, 1)
            new_bs = _largest_divisor_at_most(group_block_size, max_block_size)
            wasted_bytes = common_page - new_bs * per_token
            logger.info(
                "Using block size %d for hidden-state cache layer %s; "
                "page alignment wastes %d bytes (%.2f%%) per block",
                new_bs,
                name,
                wasted_bytes,
                wasted_bytes / common_page * 100,
            )
            aligned = replace(spec, block_size=new_bs, page_size_padded=common_page)
            hidden = replace(layer_configs[name], spec=aligned)
            groups.append(KVCacheGroup.from_layers({name: hidden}))

    return groups


def get_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Split the layers in the model into groups that share a block table.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: The KV cache config of each attention layer in the model

    Returns:
        The generated KVCacheGroups

    """
    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        unify_hybrid_kv_cache_specs(layer_configs)

    if not layer_configs:
        return []

    if hisparse_groups := get_hisparse_kv_cache_groups(vllm_config, layer_configs):
        return hisparse_groups

    if is_decoupled_ssm_kv_pages(vllm_config):
        ssm_layers = {
            k: v for k, v in layer_configs.items() if isinstance(v.spec, MambaSpec)
        }
        attn_layers = {
            k: v for k, v in layer_configs.items() if not isinstance(v.spec, MambaSpec)
        }
        if ssm_layers and attn_layers:
            attn_groups = _get_coupled_kv_cache_groups(vllm_config, attn_layers)
            # Strip alignment-era padding on decoupled SSM specs so each state
            # slot stores its exact compact state payload.
            compact_ssm_layers = {
                name: (
                    replace(lc, spec=replace(lc.spec, page_size_padded=None))
                    if isinstance(lc.spec, MambaSpec)
                    and lc.spec.page_size_padded is not None
                    else lc
                )
                for name, lc in ssm_layers.items()
            }
            ssm_groups = [
                replace(group, ssm_state_pool=True)
                for group in _get_coupled_kv_cache_groups(
                    vllm_config, compact_ssm_layers
                )
            ]
            return [*attn_groups, *ssm_groups]

    return _get_coupled_kv_cache_groups(vllm_config, layer_configs)


def get_kv_cache_groups_from_builder(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Group the layers with the builder and check the result.

    Core checks every grouping, whether it comes from the default grouping, a
    model's `SupportsKVCacheGrouping` or a platform builder.
    """
    groups = builder.get_kv_cache_groups(vllm_config, layer_configs)
    _check_exact_partition(groups, layer_configs)
    return groups


def _check_exact_partition(
    groups: list[KVCacheGroup],
    layer_configs: dict[str, KVCacheLayerConfig],
) -> None:
    """Ensure the groups partition every input layer exactly once."""
    grouped_layers: set[str] = set()
    for group in groups:
        assert not set(group.layer_names) & grouped_layers, (
            f"KV cache group overlaps: {set(group.layer_names) & grouped_layers}."
        )
        grouped_layers |= set(group.layer_names)
    missing = set(layer_configs) - grouped_layers
    assert not missing, f"KV cache groups miss layers: {sorted(missing)}."


def _layer_tp_replicas(spec: KVCacheSpec, tp_size: int, dcp_size: int) -> int:
    if not isinstance(spec, AttentionSpec) or spec.max_tp_shards is None:
        return 1
    if spec.dcp_sharded and dcp_size > 1:
        return 1
    return max(1, tp_size // spec.max_tp_shards)


def kv_cache_groups_tp_replicas(
    groups: list[KVCacheGroup], tp_size: int, dcp_size: int = 1
) -> int:
    """Consecutive TP ranks holding identical KV for every layer."""
    specs = [spec for g in groups for spec in g.kv_cache_specs.values()]
    if not specs:
        return 1
    return reduce(
        math.gcd, (_layer_tp_replicas(s, tp_size, dcp_size) for s in specs), tp_size
    )


def _max_memory_usage_bytes_from_groups(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Calculate maximum memory usage in bytes from KV cache groups.

    This correctly accounts for padding in hybrid models. For example, if a
    model has 8 full attention layers and 9 sliding window layers, they will
    be padded to 9 full + 9 sliding window for uniform group sizes.

    Each group independently claims blocks from the shared pool, so a request consumes
    the sum of the per-group block counts, i.e. `bytes_per_block * total_blocks`.
    """
    primary_groups = _primary_device_groups(kv_cache_groups)
    ssm_groups = _ssm_pool_groups(kv_cache_groups)
    total_bytes = 0
    if primary_groups:
        bytes_per_block = _pool_bytes_per_block_from_builder(
            builder, vllm_config, kv_cache_groups
        )
        total_blocks = sum(
            group.max_allocated_blocks_per_request(vllm_config)
            for group in primary_groups
        )
        total_bytes += bytes_per_block * total_blocks
    if ssm_groups:
        ssm_bytes_per_block = _ssm_pool_bytes_per_block(vllm_config, kv_cache_groups)
        ssm_blocks = sum(
            group.max_allocated_blocks_per_request(vllm_config) for group in ssm_groups
        )
        total_bytes += ssm_bytes_per_block * ssm_blocks
    return total_bytes


def _estimate_max_model_len_from_groups(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    available_memory: int,
) -> int:
    """Binary search for the maximum model length that fits in available memory.
    Returns 0 if even 1 token doesn't fit.
    """
    original_max = vllm_config.model_config.max_model_len
    hisparse_enabled = (
        vllm_config.attention_config.hisparse_config is not None
        and bool(kv_cache_groups)
    )

    def fits(model_len: int) -> bool:
        vllm_config.model_config.max_model_len = model_len
        if hisparse_enabled:
            try:
                num_blocks = available_memory // _pool_bytes_per_block_from_builder(
                    builder, vllm_config, kv_cache_groups
                )
                builder.get_kv_cache_config_from_groups(
                    vllm_config, kv_cache_groups, num_blocks
                )
            except ValueError:
                return False
        return (
            _max_memory_usage_bytes_from_groups(builder, vllm_config, kv_cache_groups)
            <= available_memory
        )

    try:
        left, right = 1, original_max
        if not fits(left):
            return 0
        result = 1
        while left <= right:
            mid = (left + right) // 2
            if fits(mid):
                result = mid
                left = mid + 1
            else:
                right = mid - 1
        return result
    finally:
        vllm_config.model_config.max_model_len = original_max


def _auto_fit_max_model_len(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    projected_groups_per_worker: list[list[KVCacheGroup]],
    available_memory: list[int],
    after_warmup: bool = False,
) -> None:
    """When max_model_len is set to -1, this function estimates the largest
    context length that can be supported with the available GPU memory.
    It uses binary search to find the maximum length that fits across all
    workers.

    Args:
        builder: The builder whose hooks drive block accounting.
        vllm_config: The global VllmConfig (will be modified in-place)
        projected_groups_per_worker: KV cache groups projected to each worker.
        available_memory: Memory available for KV cache in bytes for each
            worker.
        after_warmup: Whether this re-fits a length fitted before CUDA graph
            capture and warmup to the memory measured after them.

    """
    original_max = vllm_config.model_config.max_model_len

    if all(not groups for groups in projected_groups_per_worker):
        # All workers have empty specs (attention-free model)
        logger.info_once(
            "Auto-fit max_model_len: attention-free model, "
            "using derived max_model_len=%d",
            original_max,
        )
        return

    # Find the max_model_len that fits across all workers.
    auto_fit_max = original_max
    limiting_worker_mem = available_memory[0]
    for groups, avail_mem in zip(projected_groups_per_worker, available_memory):
        if not groups:
            continue
        worker_max = _estimate_max_model_len_from_groups(
            builder, vllm_config, groups, avail_mem
        )
        if worker_max < auto_fit_max:
            auto_fit_max = worker_max
            limiting_worker_mem = avail_mem

    if auto_fit_max <= 0:
        hint = (
            "CUDA graph capture and warmup left no memory for the KV cache. "
            "Increase `gpu_memory_utilization`, reduce the memory CUDA graphs "
            "take (fewer or smaller capture sizes in the compilation config), "
            "or use more GPUs."
            if after_warmup
            else _more_kv_cache_memory_hint(vllm_config)
        )
        raise ValueError(
            "Cannot auto-fit max_model_len: not enough GPU memory available "
            f"to serve even a single token. {hint}"
        )

    kv_cache_memory = (
        f"{format_gib(limiting_worker_mem)} GiB {_kv_cache_device_name(vllm_config)}"
    )
    if vllm_config.attention_config.hisparse_config is not None:
        host_pool_gib = format_gib(get_hisparse_host_pool_bytes(vllm_config))
        kv_cache_memory += f" + {host_pool_gib} GiB host"

    # Under the extensible KV cache the length is fitted again once CUDA graphs
    # and warmup have taken their memory; say so, and log the final length then.
    tentative = vllm_config.cache_config.enable_extensible_kv_cache and not after_warmup
    tentative_note = (
        "; the final length is set after CUDA graph capture and warmup"
        if tentative
        else ""
    )
    if auto_fit_max >= original_max:
        if after_warmup:
            logger.info(
                "Auto-fit max_model_len: using max_model_len=%d, which fits in "
                "the KV cache memory left after CUDA graph capture and warmup (%s).",
                original_max,
                kv_cache_memory,
            )
            return
        # The model's full context length fits in memory
        logger.info_once(
            "Auto-fit max_model_len: full model context length %d fits in "
            "available KV cache memory (%s)%s",
            original_max,
            kv_cache_memory,
            tentative_note,
        )
        return

    # Need to reduce max_model_len to fit in memory
    vllm_config.model_config.max_model_len = auto_fit_max
    if tentative:
        logger.info_once(
            "Auto-fit max_model_len: reduced from %d to %d to fit in "
            "available KV cache memory (%s)%s",
            original_max,
            auto_fit_max,
            kv_cache_memory,
            tentative_note,
        )
        return

    left = (
        f"{kv_cache_memory} left for the KV cache after CUDA graph capture and warmup"
        if after_warmup
        else f"{kv_cache_memory} available for the KV cache"
    )
    if auto_fit_max >= AUTO_FIT_SHORT_MAX_MODEL_LEN:
        logger.info(
            "--max-model-len auto reduced max_model_len from %d to %d (%s).",
            original_max,
            auto_fit_max,
            left,
        )
        return
    hint = (
        "Increase `gpu_memory_utilization` or set --max-model-len explicitly."
        if vllm_config.cache_config.resolved_gpu_memory_utilization < 1.0
        else "Use more GPUs or set --max-model-len explicitly."
    )
    logger.warning(
        "--max-model-len auto reduced max_model_len from %d to %d (%s). "
        "Requests longer than %d tokens will be rejected. %s",
        original_max,
        auto_fit_max,
        left,
        auto_fit_max,
        hint,
    )


def _project_kv_cache_groups_to_worker(
    global_kv_cache_groups: list[KVCacheGroup],
    worker_spec: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Projects global KV cache groups onto a single worker's assigned layers.

    In pipeline parallelism, each worker only owns a subset of layers. This
    function filters the global groups to include only layers present on the
    given worker.

    Args:
        global_kv_cache_groups: The global KV cache groups for the whole model.
        worker_spec: The KV cache spec of each layer on this worker.

    Returns:
        The projected KV cache groups containing only this worker's layers.

    """
    projected_groups: list[KVCacheGroup] = []
    for group in global_kv_cache_groups:
        worker_layer_names = [
            layer_name for layer_name in group.layer_names if layer_name in worker_spec
        ]
        if len(worker_layer_names) == len(group.layer_names):
            projected_groups.append(group)
            continue
        projected_groups.append(
            replace(
                group,
                kv_cache_specs={
                    name: group.kv_cache_specs[name] for name in worker_layer_names
                },
                unprojected_specs=group.distinct_specs,
            )
        )
    return projected_groups


def _apply_dsv41_encoder_only_transfer_profile(
    kv_cache_groups: list[KVCacheGroup],
    kv_source_layer_ids: Sequence[int],
    index_source_layer_ids: Sequence[int],
    compress_ratios: Sequence[int] | None = None,
) -> None:
    """Select the model's explicit P->D transfer groups for encoder-only handoff.

    Transfers:
    1. Global Main-KV and Indexer-K (`kv_source_layer_ids`, `prefix_cacheable=True`),
    2. Encoder-side `L0..{boundary-1}` SWA (`prefix_cacheable=False`),
    3. Encoder-side `L0..{boundary-1}` ratio>1 compressor continuation rings
       (`CircularBufferManager`, `prefix_cacheable=False`) so Decode skipping
       `L0..{boundary-1}` preserves open half-pairs on odd-length prompts, and
    4. The L{boundary} boundary activation cache (`HiddenStateCacheSpec`,
       `prefix_cacheable=False`).

    Decoder-local `L{boundary}..` SWA and DSpark draft groups stay D-local
    (`enable_kv_transfer=False`). Mooncake L2 caches only
    `prefix_cacheable_group_ids` (the global Main-KV/Indexer-K group), so
    `L0..{boundary-1}` SWA, compressor rings, and `h_20` never pollute L2.
    """
    source_ids = set(kv_source_layer_ids)
    if not source_ids or not source_ids <= set(index_source_layer_ids):
        raise ValueError(
            "dsv41_encoder_only_prefill requires an Indexer-K producer for "
            "every Main-KV source."
        )
    boundary = max(source_ids)
    expected_global = {
        suffix
        for layer_id in source_ids
        for suffix in (
            f".layers.{layer_id}.attn",
            f".layers.{layer_id}.attn.indexer.k_cache",
        )
    }
    expected_encoder_swa = {
        f".layers.{layer_id}.attn.swa_cache" for layer_id in range(boundary)
    }
    expected_boundary = {f".layers.{boundary}.boundary_cache"}
    candidate_compressor = {
        f".layers.{layer_id}.attn.compressor.state_cache"
        for layer_id in source_ids
        if layer_id < boundary
        and (
            compress_ratios is None
            or (layer_id < len(compress_ratios) and compress_ratios[layer_id] > 1)
        )
    }
    require_compressor = compress_ratios is not None

    seen_global: set[str] = set()
    seen_encoder_swa: set[str] = set()
    seen_boundary: set[str] = set()
    seen_compressor: set[str] = set()

    def _is_draft_layer_name(name: str) -> bool:
        return name.startswith(("draft_model.", "draft.", "speculator.")) or (
            ".draft_model." in name or ".speculator." in name
        )

    for group in kv_cache_groups:
        is_swa_group = issubclass(group.manager_cls, SlidingWindowManager)
        is_dflash_group = issubclass(group.manager_cls, DFlashSlidingWindowManager)
        is_ring_group = issubclass(group.manager_cls, CircularBufferManager)
        matched_global = (
            set()
            if is_swa_group or is_ring_group
            else {
                suffix
                for name in group.layer_names
                if not _is_draft_layer_name(name)
                for suffix in expected_global
                if name.endswith(suffix)
            }
        )
        matched_swa = (
            set()
            if is_dflash_group or is_ring_group
            else {
                suffix
                for name in group.layer_names
                if not _is_draft_layer_name(name)
                for suffix in expected_encoder_swa
                if name.endswith(suffix)
            }
        )
        matched_boundary = (
            set()
            if is_dflash_group or is_ring_group
            else {
                suffix
                for name in group.layer_names
                if not _is_draft_layer_name(name)
                for suffix in expected_boundary
                if name.endswith(suffix)
            }
        )
        matched_compressor = (
            set()
            if is_dflash_group
            else {
                suffix
                for name in group.layer_names
                if not _is_draft_layer_name(name)
                for suffix in candidate_compressor
                if name.endswith(suffix)
            }
        )
        kinds = (
            int(bool(matched_global))
            + int(bool(matched_swa))
            + int(bool(matched_boundary))
            + int(bool(matched_compressor))
        )
        if kinds > 1:
            raise ValueError(
                "dsv41_encoder_only_prefill requires global KV, encoder SWA, "
                "encoder compressor rings, and boundary cache groups to stay "
                "separate."
            )
        if matched_global:
            if (
                len(matched_global) != len(group.layer_names)
                or not group.prefix_cacheable
            ):
                raise ValueError(
                    "dsv41_encoder_only_prefill requires global Main-KV/Indexer-K "
                    "groups that do not mix with local state."
                )
            if matched_global & seen_global:
                raise ValueError(
                    "dsv41_encoder_only_prefill found duplicate global cache groups."
                )
            group.enable_kv_transfer = True
            seen_global.update(matched_global)
        elif matched_swa:
            if len(matched_swa) != len(group.layer_names) or group.prefix_cacheable:
                raise ValueError(
                    "dsv41_encoder_only_prefill requires L0..boundary-1 SWA "
                    "groups to be non-prefix-cacheable and separate from "
                    "decoder-local SWA."
                )
            if matched_swa & seen_encoder_swa:
                raise ValueError(
                    "dsv41_encoder_only_prefill found duplicate encoder SWA groups."
                )
            group.enable_kv_transfer = True
            seen_encoder_swa.update(matched_swa)
        elif matched_boundary:
            if (
                len(matched_boundary) != len(group.layer_names)
                or group.prefix_cacheable
                or not all(
                    isinstance(spec, HiddenStateCacheSpec)
                    for spec in group.kv_cache_specs.values()
                )
            ):
                raise ValueError(
                    "dsv41_encoder_only_prefill requires the boundary cache "
                    "group to be a dedicated non-prefix-cacheable "
                    "HiddenStateCacheSpec group."
                )
            if matched_boundary & seen_boundary:
                raise ValueError(
                    "dsv41_encoder_only_prefill found duplicate boundary cache groups."
                )
            group.enable_kv_transfer = True
            seen_boundary.update(matched_boundary)
        elif matched_compressor:
            if (
                len(matched_compressor) != len(group.layer_names)
                or group.prefix_cacheable
                or not is_ring_group
            ):
                raise ValueError(
                    "dsv41_encoder_only_prefill requires encoder compressor "
                    "continuation rings to be dedicated non-prefix-cacheable "
                    "CircularBufferManager groups."
                )
            if matched_compressor & seen_compressor:
                raise ValueError(
                    "dsv41_encoder_only_prefill found duplicate encoder "
                    "compressor ring groups."
                )
            group.enable_kv_transfer = True
            seen_compressor.update(matched_compressor)
        else:
            group.enable_kv_transfer = False

    if seen_global != expected_global:
        raise ValueError(
            "dsv41_encoder_only_prefill is missing required global cache "
            f"groups: {sorted(expected_global - seen_global)}."
        )
    if seen_encoder_swa != expected_encoder_swa:
        raise ValueError(
            "dsv41_encoder_only_prefill is missing required encoder SWA "
            f"layers: {sorted(expected_encoder_swa - seen_encoder_swa)}."
        )
    if seen_boundary != expected_boundary:
        raise ValueError(
            "dsv41_encoder_only_prefill is missing required boundary cache "
            f"group: {sorted(expected_boundary - seen_boundary)}."
        )
    if require_compressor and seen_compressor != candidate_compressor:
        raise ValueError(
            "dsv41_encoder_only_prefill is missing required encoder "
            "compressor continuation rings: "
            f"{sorted(candidate_compressor - seen_compressor)}."
        )


def _apply_dsv41_exact_yoco_transfer_profile(
    kv_cache_groups: list[KVCacheGroup],
    kv_source_layer_ids: Sequence[int],
    index_source_layer_ids: Sequence[int],
    num_hidden_layers: int,
    compress_ratios: Sequence[int] | None = None,
    *,
    expect_draft_swa: bool = False,
) -> None:
    """Select the model's explicit P->D transfer groups for exact YOCO handoff.

    Transfers (all TP-replicated, `max_tp_shards=1`):
    1. Global Main-KV and Indexer-K (`kv_source_layer_ids`, `prefix_cacheable=True`),
    2. Complete target `L0..{num_hidden_layers-1}` SWA (`prefix_cacheable=False`),
    3. Encoder-side `L0..{boundary-1}` ratio>1 compressor continuation rings
       (`CircularBufferManager`, `prefix_cacheable=False`) so Decode computing
       token `N-1` on even-length prompts preserves open half-pairs, and
    4. DSpark draft SWA (`prefix_cacheable=False`, when present).

    No `h_20` boundary activation cache (`HiddenStateCacheSpec`) is used.
    Mooncake L2 caches only `prefix_cacheable_group_ids` (Global Main-KV and
    Indexer-K), so SWA KV, compressor rings, and DSpark SWA KV never pollute L2.
    """
    source_ids = set(kv_source_layer_ids)
    if not source_ids or not source_ids <= set(index_source_layer_ids):
        raise ValueError(
            "dsv41_exact_yoco_handoff requires an Indexer-K producer for "
            "every Main-KV source."
        )
    boundary = max(source_ids)
    expected_global = {
        suffix
        for layer_id in source_ids
        for suffix in (
            f".layers.{layer_id}.attn",
            f".layers.{layer_id}.attn.indexer.k_cache",
        )
    }
    expected_target_swa = {
        f".layers.{layer_id}.attn.swa_cache" for layer_id in range(num_hidden_layers)
    }
    candidate_compressor = {
        f".layers.{layer_id}.attn.compressor.state_cache"
        for layer_id in source_ids
        if layer_id < boundary
        and (
            compress_ratios is None
            or (layer_id < len(compress_ratios) and compress_ratios[layer_id] > 1)
        )
    }
    require_compressor = compress_ratios is not None

    seen_global: set[str] = set()
    seen_target_swa: set[str] = set()
    seen_compressor: set[str] = set()
    seen_draft_swa: set[str] = set()

    def _is_draft_layer_name(name: str) -> bool:
        return name.startswith(("draft_model.", "draft.", "speculator.")) or (
            ".draft_model." in name or ".speculator." in name
        )

    def _is_draft_swa_name(name: str) -> bool:
        if not name.endswith(".attn.swa_cache"):
            return False
        if _is_draft_layer_name(name):
            return True
        # DSpark V4.1 draft SWA layers register as
        # `model.layers.{40..42}.attn.swa_cache` (layer index >= target layers).
        marker = ".layers."
        idx = name.rfind(marker)
        if idx >= 0:
            rest = name[idx + len(marker) :]
            lid_str, dot, _ = rest.partition(".")
            if dot and lid_str.isdigit() and int(lid_str) >= num_hidden_layers:
                return True
        return False

    for group in kv_cache_groups:
        if any(
            isinstance(spec, HiddenStateCacheSpec)
            for spec in group.kv_cache_specs.values()
        ):
            raise ValueError(
                "dsv41_exact_yoco_handoff does not use HiddenStateCacheSpec "
                "boundary caches."
            )
        is_swa_group = issubclass(group.manager_cls, SlidingWindowManager)
        is_dflash_group = issubclass(group.manager_cls, DFlashSlidingWindowManager)
        is_ring_group = issubclass(group.manager_cls, CircularBufferManager)
        matched_global = (
            set()
            if is_swa_group or is_ring_group
            else {
                suffix
                for name in group.layer_names
                if not _is_draft_layer_name(name)
                for suffix in expected_global
                if name.endswith(suffix)
            }
        )
        matched_target_swa = (
            set()
            if not is_swa_group or is_dflash_group or is_ring_group
            else {
                suffix
                for name in group.layer_names
                if not _is_draft_swa_name(name)
                for suffix in expected_target_swa
                if name.endswith(suffix)
            }
        )
        matched_draft_swa = (
            set()
            if not is_swa_group or is_dflash_group or is_ring_group
            else {name for name in group.layer_names if _is_draft_swa_name(name)}
        )
        matched_compressor = (
            set()
            if is_dflash_group
            else {
                suffix
                for name in group.layer_names
                if not _is_draft_layer_name(name)
                for suffix in candidate_compressor
                if name.endswith(suffix)
            }
        )
        kinds = (
            int(bool(matched_global))
            + int(bool(matched_target_swa))
            + int(bool(matched_draft_swa))
            + int(bool(matched_compressor))
        )
        if kinds > 1:
            raise ValueError(
                "dsv41_exact_yoco_handoff requires global KV, target SWA, "
                "draft SWA, and encoder compressor rings to stay in separate "
                "KV cache groups."
            )
        if matched_global:
            if (
                len(matched_global) != len(group.layer_names)
                or not group.prefix_cacheable
            ):
                raise ValueError(
                    "dsv41_exact_yoco_handoff requires global Main-KV/Indexer-K "
                    "groups that do not mix with local state."
                )
            if matched_global & seen_global:
                raise ValueError(
                    "dsv41_exact_yoco_handoff found duplicate global cache groups."
                )
            group.enable_kv_transfer = True
            seen_global.update(matched_global)
        elif matched_target_swa:
            if (
                len(matched_target_swa) != len(group.layer_names)
                or group.prefix_cacheable
            ):
                raise ValueError(
                    "dsv41_exact_yoco_handoff requires target L0..39 SWA groups "
                    "to be non-prefix-cacheable and separate from draft SWA."
                )
            if matched_target_swa & seen_target_swa:
                raise ValueError(
                    "dsv41_exact_yoco_handoff found duplicate target SWA groups."
                )
            group.enable_kv_transfer = True
            seen_target_swa.update(matched_target_swa)
        elif matched_draft_swa:
            if (
                len(matched_draft_swa) != len(group.layer_names)
                or group.prefix_cacheable
            ):
                raise ValueError(
                    "dsv41_exact_yoco_handoff requires DSpark draft SWA groups "
                    "to be non-prefix-cacheable and separate from target SWA."
                )
            if matched_draft_swa & seen_draft_swa:
                raise ValueError(
                    "dsv41_exact_yoco_handoff found duplicate draft SWA groups."
                )
            group.enable_kv_transfer = True
            seen_draft_swa.update(matched_draft_swa)
        elif matched_compressor:
            if (
                len(matched_compressor) != len(group.layer_names)
                or group.prefix_cacheable
                or not is_ring_group
            ):
                raise ValueError(
                    "dsv41_exact_yoco_handoff requires encoder compressor "
                    "continuation rings to be dedicated non-prefix-cacheable "
                    "CircularBufferManager groups."
                )
            if matched_compressor & seen_compressor:
                raise ValueError(
                    "dsv41_exact_yoco_handoff found duplicate encoder "
                    "compressor ring groups."
                )
            group.enable_kv_transfer = True
            seen_compressor.update(matched_compressor)
        else:
            group.enable_kv_transfer = False

    if seen_global != expected_global:
        raise ValueError(
            "dsv41_exact_yoco_handoff is missing required global cache "
            f"groups: {sorted(expected_global - seen_global)}."
        )
    if seen_target_swa != expected_target_swa:
        raise ValueError(
            "dsv41_exact_yoco_handoff is missing required target SWA "
            f"layers: {sorted(expected_target_swa - seen_target_swa)}."
        )
    if require_compressor and seen_compressor != candidate_compressor:
        raise ValueError(
            "dsv41_exact_yoco_handoff is missing required encoder "
            "compressor continuation rings: "
            f"{sorted(candidate_compressor - seen_compressor)}."
        )
    if expect_draft_swa and not seen_draft_swa:
        raise ValueError(
            "dsv41_exact_yoco_handoff with DSpark speculative decoding is "
            "missing required draft SWA KV cache groups."
        )


def get_pipeline_stages(
    vllm_config: VllmConfig,
    kv_cache_configs: list[KVCacheConfig],
) -> tuple[KVCacheStage, ...]:
    """The KV cache of every pipeline stage, described by the first worker of
    each stage (workers are ordered by PP rank, then by PCP and TP rank)."""
    pipeline_parallel_size = vllm_config.parallel_config.pipeline_parallel_size
    workers_per_stage = len(kv_cache_configs) // pipeline_parallel_size
    builder = get_kv_cache_config_builder(vllm_config)
    return tuple(
        KVCacheStage(
            bytes_per_block=_pool_bytes_per_block_from_builder(
                builder, vllm_config, config.kv_cache_groups
            )
        )
        for config in kv_cache_configs[::workers_per_stage]
    )


def get_kv_cache_configs(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
    available_memory: list[int],
    global_kv_cache_groups: list[KVCacheGroup],
) -> list[KVCacheConfig]:
    """Generates the KV cache configurations for a model.
    Since we use a shared centralized controller for all workers, we need the
    `kv_cache_config` to be consistent across all workers to make sure
    the KV cache allocation can be applied to all workers. However, different
    workers may have different memory available, and different type of layers
    (when pipeline parallel is enabled). To handle the difference between
    workers, the current implementation is:
    1. Merge the KV cache specs of all workers to get the KVCacheSpecs for
       the whole model.
    2. Generate the KV cache groups based on the layer ratio of the whole model.
       This also handles spec unification for hybrid models.
       (Steps 1-2 are done by `get_global_kv_cache_groups`.)
    3. Handle auto-fit max_model_len and memory checks using per-worker
       projected groups to account for PP sharding.
    4. Generate the KV cache configs for each worker based on the KV cache
       grouping strategy. (This is reasonable because the layer ratio of
       different PP stages are similar.)
    5. Change the num_blocks of each worker to the smallest among all workers
       and shrink tensor sizes proportionally to avoid allocating unused memory.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: List of dict[layer_name, KVCacheLayerConfig] for each
            worker.
        available_memory: Memory available for KV cache in bytes for each
            worker.
        global_kv_cache_groups: From `get_global_kv_cache_groups`.

    Returns:
        The generated KVCacheConfigs for each worker.

    """
    builder = get_kv_cache_config_builder(vllm_config)

    # If original_max_model_len was -1, automatically
    # determine the maximum model length that fits in available GPU memory.
    # We use per-worker projected groups to account for PP sharding.
    projected_groups_per_worker = [
        _project_kv_cache_groups_to_worker(global_kv_cache_groups, worker_spec)
        for worker_spec in layer_configs
    ]
    if getattr(vllm_config, "uses_dsv41_encoder_only_handoff", False) is True:
        hf_config = vllm_config.model_config.hf_text_config
        compress_ratios = getattr(hf_config, "compress_ratios", None)
        for groups in projected_groups_per_worker:
            _apply_dsv41_encoder_only_transfer_profile(
                groups,
                hf_config.kv_source_layer_ids,
                hf_config.index_source_layer_ids,
                compress_ratios,
            )
    elif getattr(vllm_config, "uses_dsv41_exact_yoco_handoff", False) is True:
        hf_config = vllm_config.model_config.hf_text_config
        compress_ratios = getattr(hf_config, "compress_ratios", None)
        expect_draft_swa = getattr(vllm_config, "speculative_config", None) is not None
        for groups in projected_groups_per_worker:
            _apply_dsv41_exact_yoco_transfer_profile(
                groups,
                hf_config.kv_source_layer_ids,
                hf_config.index_source_layer_ids,
                hf_config.num_hidden_layers,
                compress_ratios,
                expect_draft_swa=expect_draft_swa,
            )

    is_decoupled = any(
        _has_decoupled_ssm_groups(groups) for groups in projected_groups_per_worker
    )

    # If `num_gpu_blocks_override` is set, the cache size that will actually
    # be allocated is decoupled from the profiled `available_memory`. Reflect
    # that in `available_memory` here so auto-fit, the admission check, and
    # the per-worker config builder all plan against the same effective
    # capacity.
    override = vllm_config.cache_config.num_gpu_blocks_override
    if override is not None:
        adjusted_memory: list[int] = []
        for groups, avail_mem in zip(projected_groups_per_worker, available_memory):
            if not groups:
                adjusted_memory.append(avail_mem)
                continue
            bytes_per_block = _pool_bytes_per_block_from_builder(
                builder, vllm_config, groups
            )
            if is_decoupled and _has_decoupled_ssm_groups(groups):
                _, desired_ssm = _desired_ssm_num_blocks(
                    vllm_config, _ssm_pool_groups(groups)
                )
                ssm_bytes = desired_ssm * _ssm_pool_bytes_per_block(vllm_config, groups)
                profiled_blocks = (
                    max(0, avail_mem - ssm_bytes) // bytes_per_block
                    if bytes_per_block > 0
                    else override
                )
                logger.info(
                    "Overriding num_gpu_blocks=%d with num_gpu_blocks_override=%d",
                    profiled_blocks,
                    override,
                )
                adjusted_memory.append(override * bytes_per_block + ssm_bytes)
            else:
                logger.info(
                    "Overriding num_gpu_blocks=%d with num_gpu_blocks_override=%d",
                    avail_mem // bytes_per_block,
                    override,
                )
                adjusted_memory.append(override * bytes_per_block)
        available_memory = adjusted_memory

    # Reserve the null block BlockPool permanently holds back, so auto-fit and
    # the capacity check both plan against usable blocks. Allocation below
    # still uses the full memory.
    check_memory = [
        (
            avail_mem - _null_block_reserve_bytes(builder, vllm_config, groups)
            if groups
            else avail_mem
        )
        for groups, avail_mem in zip(projected_groups_per_worker, available_memory)
    ]

    if vllm_config.model_config.original_max_model_len == -1:
        _auto_fit_max_model_len(
            builder, vllm_config, projected_groups_per_worker, check_memory
        )

    # Check if the available memory is enough per worker.
    for groups, avail_mem in zip(projected_groups_per_worker, check_memory):
        if not groups:
            continue
        _check_enough_kv_cache_memory(builder, vllm_config, groups, avail_mem)

    kv_cache_configs: list[KVCacheConfig] = []
    if is_decoupled:
        worker_plans: list[tuple[int, int, bool, bool]] = []
        for (
            projected_groups,
            layer_configs_one_worker,
            available_memory_one_worker,
        ) in zip(projected_groups_per_worker, layer_configs, available_memory):
            assert sum(len(group.layer_names) for group in projected_groups) == len(
                layer_configs_one_worker
            ), "Some layers are not assigned to any group."
            attn_num_blocks, ssm_num_blocks = _plan_decoupled_ssm_pool_blocks(
                vllm_config, projected_groups, available_memory_one_worker
            )
            has_local_attn = any(
                g.kv_cache_specs for g in _primary_device_groups(projected_groups)
            )
            has_local_ssm = any(
                g.kv_cache_specs for g in _ssm_pool_groups(projected_groups)
            )
            worker_plans.append(
                (attn_num_blocks, ssm_num_blocks, has_local_attn, has_local_ssm)
            )
        min_ssm_num_blocks = min(
            (ssm_n for _, ssm_n, _, has_ssm in worker_plans if has_ssm),
            default=min(ssm_n for _, ssm_n, *_ in worker_plans),
        )
        # Recompute each worker's primary block count against the converged
        # `min_ssm_num_blocks` so PP stages with fewer SSM layers reclaim freed
        # SSM memory for primary attention pages.
        recomputed_attn: list[int] = []
        for projected_groups, avail_mem, (attn_n, _, has_attn, _) in zip(
            projected_groups_per_worker, available_memory, worker_plans
        ):
            if not has_attn:
                continue
            if override is not None:
                recomputed_attn.append(attn_n)
                continue
            ssm_bytes = min_ssm_num_blocks * _ssm_pool_bytes_per_block(
                vllm_config, projected_groups
            )
            attn_bpb = _pool_bytes_per_block(vllm_config, projected_groups)
            recomputed_attn.append(
                max(0, avail_mem - ssm_bytes) // attn_bpb if attn_bpb > 0 else attn_n
            )
        min_num_blocks = min(
            recomputed_attn,
            default=min(attn_n for attn_n, *_ in worker_plans),
        )
        for projected_groups in projected_groups_per_worker:
            kv_cache_configs.append(
                _build_decoupled_ssm_kv_cache_config(
                    vllm_config,
                    projected_groups,
                    min_num_blocks,
                    min_ssm_num_blocks,
                )
            )
    else:
        for (
            projected_groups,
            layer_configs_one_worker,
            available_memory_one_worker,
        ) in zip(projected_groups_per_worker, layer_configs, available_memory):
            assert sum(len(group.layer_names) for group in projected_groups) == len(
                layer_configs_one_worker
            ), "Some layers are not assigned to any group."
            bytes_per_block = _pool_bytes_per_block_from_builder(
                builder, vllm_config, projected_groups
            )
            num_blocks = (
                available_memory_one_worker // bytes_per_block
                if projected_groups
                else 1
            )
            kv_cache_configs.append(
                builder.get_kv_cache_config_from_groups(
                    vllm_config, projected_groups, num_blocks
                )
            )

        # Change the num_blocks of each rank to the smallest among all ranks.
        # We also need to shrink the tensor size proportionally to avoid
        # allocating unused memory.
        min_num_blocks = min(
            kv_cache_config.num_blocks for kv_cache_config in kv_cache_configs
        )
        for i, kv_cache_config in enumerate(kv_cache_configs):
            if kv_cache_config.num_blocks == min_num_blocks:
                continue
            # Re-plan with exactly the smallest rank's block count, so strides and
            # offsets stay consistent with the shrunken allocation.
            kv_cache_configs[i] = builder.get_kv_cache_config_from_groups(
                vllm_config,
                kv_cache_config.kv_cache_groups,
                min_num_blocks,
            )

    for kv_cache_config in kv_cache_configs:
        kv_cache_config.kv_tp_replicas = kv_cache_groups_tp_replicas(
            kv_cache_config.kv_cache_groups,
            vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.parallel_config.decode_context_parallel_size,
        )

    # Every worker receives the scheduler's new_block_ids_to_zero.
    needs_kv_cache_zeroing = any(cfg.needs_kv_cache_zeroing for cfg in kv_cache_configs)
    for cfg in kv_cache_configs:
        cfg.needs_kv_cache_zeroing = needs_kv_cache_zeroing

    return kv_cache_configs


def resolve_mamba_block_size(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
) -> int | None:
    """Mamba block size for every worker's prefix-caching Mamba specs, or None if
    the workers already agree.

    Each worker sizes its Mamba blocks from the attention layers it holds, which
    a pipeline stage may lack, but the scheduler aligns every Mamba group to one
    size. The result is the largest size that every attention block size of the
    model is a multiple of.
    """
    if not vllm_config.cache_config.enable_prefix_caching:
        return None
    configs = [lc for worker in layer_configs for lc in worker.values()]
    mamba_sizes = {
        lc.spec.block_size for lc in configs if isinstance(lc.spec, MambaSpec)
    }
    if len(mamba_sizes) <= 1:
        return None
    return math.gcd(
        *(
            lc.spec.block_size
            for lc in configs
            if not isinstance(lc.spec, MambaSpec)
            and lc.manager_cls.prefix_cacheable(lc.manager_config)
        )
    )


def get_global_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
) -> list[KVCacheGroup]:
    """Group the layers of the whole model (all workers' specs merged)."""
    builder = get_kv_cache_config_builder(vllm_config)

    # Merge the KV cache specs of all workers. Different PP stages may have
    # different layer names, and different TP ranks of the same PP stage should
    # have the same KV cache spec.
    merged_layer_configs: dict[str, KVCacheLayerConfig] = {}
    for layer_configs_one_worker in layer_configs:
        for layer_name, layer_config in layer_configs_one_worker.items():
            if layer_name not in merged_layer_configs:
                merged_layer_configs[layer_name] = layer_config
            else:
                assert merged_layer_configs[layer_name] == layer_config, (
                    "The KV cache configs for the same layer are different "
                    "across workers. This is not supported yet."
                )

    # When speculating with more than 1 speculative module (e.g. multi-layered MTP)
    # tag every sliding window with how many extra tokens to retain in the window.
    extra_retained_tokens = vllm_config.num_reprefillable_tokens
    for layer_name, layer_config in merged_layer_configs.items():
        config = layer_config.manager_config
        if isinstance(config.params, SlidingWindowManager.Params):
            merged_layer_configs[layer_name] = replace(
                layer_config,
                manager_config=config.replace_params(
                    extra_retained_tokens=(
                        config.params.extra_retained_tokens + extra_retained_tokens
                    )
                ),
            )

    # Get global KV cache groups. This also handles spec unification for
    # hybrid models when disable_hybrid_kv_cache_manager is enabled.
    # After this call, merged_layer_configs may be modified in-place.
    return get_kv_cache_groups_from_builder(builder, vllm_config, merged_layer_configs)


class DefaultKVCacheConfigBuilder(KVCacheConfigBuilder):
    """Default grouping and placement, backed by the module-level functions here.

    !!! note
        This class is part of the experimental `KVCacheConfigBuilder`
        interface and is subject to change.

    Subclasses override only the hooks they need. The planning flow and its
    invariants (`num_gpu_blocks_override`, null-block reservation, auto-fit,
    admission checks, cross-rank convergence) stay in the Core-owned
    `get_kv_cache_configs`.
    """

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        """See `KVCacheConfigBuilder.get_kv_cache_groups`.

        A model implementing `SupportsKVCacheGrouping` owns the grouping
        decision; otherwise the default grouping is used.
        """
        if not vllm_config.model_config.supports_kv_cache_grouping:
            return get_kv_cache_groups(vllm_config, layer_configs)
        if vllm_config.attention_config.hisparse_config is not None:
            raise ValueError(
                "A model-declared get_kv_cache_groups cannot be combined "
                "with HiSparse, which owns its own KV cache grouping. "
                "Remove one of them."
            )
        model_cls, _ = vllm_config.model_config.registry.resolve_model_cls(
            vllm_config.model_config.architectures,
            vllm_config.model_config,
        )
        return model_cls.get_kv_cache_groups(vllm_config, layer_configs)

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        """See `KVCacheConfigBuilder.get_kv_cache_config_from_groups`."""
        return get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)


def shrink_kv_cache_configs(
    vllm_config: VllmConfig,
    kv_cache_configs: list[KVCacheConfig],
    num_blocks: int,
    *,
    ssm_num_blocks: int | None = None,
) -> None:
    """Lower num_blocks (and optionally ssm_num_blocks) of every config in place
    after measured sizing. The tensors' size follows (their strides and offsets
    keep describing the reservation). Raises if max_model_len no longer fits.
    """
    builder = get_kv_cache_config_builder(vllm_config)
    for kv_cache_config in kv_cache_configs:
        assert num_blocks <= kv_cache_config.num_blocks
        resolved_ssm = (
            ssm_num_blocks
            if ssm_num_blocks is not None
            else kv_cache_config.ssm_num_blocks
        )
        if resolved_ssm is not None and kv_cache_config.ssm_num_blocks is not None:
            assert resolved_ssm <= kv_cache_config.ssm_num_blocks
        new_tensors: list[KVCacheTensor] = []
        for tensor in kv_cache_config.kv_cache_tensors:
            if tensor.host_resident:
                new_tensors.append(tensor)
            elif tensor.ssm_state_pool:
                if (
                    resolved_ssm is not None
                    and kv_cache_config.ssm_num_blocks is not None
                    and kv_cache_config.ssm_num_blocks > 0
                ):
                    new_tensors.append(
                        replace(
                            tensor,
                            size=(
                                resolved_ssm
                                * tensor.size
                                // kv_cache_config.ssm_num_blocks
                            ),
                        )
                    )
                else:
                    new_tensors.append(tensor)
            else:
                new_tensors.append(
                    replace(
                        tensor,
                        size=num_blocks * tensor.size // kv_cache_config.num_blocks,
                    )
                )
        kv_cache_config.kv_cache_tensors = new_tensors
        groups = kv_cache_config.kv_cache_groups
        if groups:
            decoupled = _has_decoupled_ssm_groups(groups)
            if decoupled:
                # Validate the decoupled SSM pool separately and check primary
                # usable bytes against primary groups only.
                min_ssm_blocks, _ = _desired_ssm_num_blocks(
                    vllm_config, _ssm_pool_groups(groups)
                )
                if resolved_ssm is None or resolved_ssm < min_ssm_blocks:
                    raise ValueError(
                        f"Decoupled SSM state pool has {resolved_ssm} slots, "
                        f"which is smaller than the minimum {min_ssm_blocks} "
                        "slots required to serve one request."
                    )
                groups = _primary_device_groups(groups)
            if not decoupled or any(group.kv_cache_specs for group in groups):
                _check_enough_kv_cache_memory(
                    builder,
                    vllm_config,
                    groups,
                    (num_blocks - 1)
                    * _pool_bytes_per_block_from_builder(builder, vllm_config, groups),
                    after_warmup=True,
                )
        kv_cache_config.num_blocks = num_blocks
        if resolved_ssm is not None and kv_cache_config.ssm_num_blocks is not None:
            kv_cache_config.ssm_num_blocks = resolved_ssm


def finalize_extensible_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_configs: list[KVCacheConfig],
    scheduler_kv_cache_config: KVCacheConfig,
    compilation_times: list["CompilationTimes"],
) -> int:
    """Settle the KV cache size from the memory workers measured after warmup.

    Every rank must agree on one block count, so the minimum becomes the
    scheduler's num_blocks (and ssm_num_blocks for decoupled SSM pools); the
    caller commits them on the workers.
    """
    # No measurements: the elastic-EP scale-up path skips warmup. Elastic EP
    # leaves the extensible KV cache off, so this branch is not reached; it
    # keeps the capacity.
    block_counts = (
        times.num_kv_blocks
        for times in compilation_times
        if times.num_kv_blocks is not None
    )
    num_blocks = min(block_counts, default=scheduler_kv_cache_config.num_blocks)
    num_blocks = min(num_blocks, scheduler_kv_cache_config.num_blocks)

    ssm_num_blocks = scheduler_kv_cache_config.ssm_num_blocks
    if scheduler_kv_cache_config.has_decoupled_ssm_pool and ssm_num_blocks is not None:
        ssm_block_counts = (
            ssm_blocks
            for times in compilation_times
            if (ssm_blocks := getattr(times, "ssm_num_kv_blocks", None)) is not None
        )
        measured_ssm = min(ssm_block_counts, default=ssm_num_blocks)
        ssm_num_blocks = min(measured_ssm, ssm_num_blocks)

    if vllm_config.model_config.original_max_model_len == -1:
        # The context length was fitted to the reserved capacity, before CUDA
        # graphs and warmup took their share; fit it again to the measured one.
        builder = get_kv_cache_config_builder(vllm_config)
        groups_per_worker: list[list[KVCacheGroup]] = []
        for config in kv_cache_configs:
            groups = config.kv_cache_groups
            if _has_decoupled_ssm_groups(groups):
                # Fixed/decoupled SSM state slots live in their own pool, so
                # auto-fit evaluates primary groups against primary usable
                # bytes alone.
                primary_groups = _primary_device_groups(groups)
                groups_per_worker.append(
                    primary_groups
                    if any(g.kv_cache_specs for g in primary_groups)
                    else []
                )
            else:
                groups_per_worker.append(groups)
        available_memory = [
            (num_blocks - 1)
            * _pool_bytes_per_block_from_builder(builder, vllm_config, groups)
            if groups
            else 0
            for groups in groups_per_worker
        ]
        _auto_fit_max_model_len(
            builder, vllm_config, groups_per_worker, available_memory, after_warmup=True
        )
    shrink_kv_cache_configs(
        vllm_config,
        kv_cache_configs + [scheduler_kv_cache_config],
        num_blocks,
        ssm_num_blocks=ssm_num_blocks,
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    if scheduler_kv_cache_config.kv_cache_groups:
        update_kv_cache_capacity(vllm_config, scheduler_kv_cache_config)
    return num_blocks
