# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache planning runs upstream's code unless a decoupled SSM state pool (or
a group the upstream path does not cover) is involved: the upstream paths must
agree with the fork implementations they stand in for."""

import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import (
    new_kv_cache_layer,
    new_mamba_layer,
    new_sliding_window_layer,
)
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout


def _planning_config(block_size: int, layout: KVCacheLayout, decoupled: bool):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=4096,
            original_max_model_len=4096,
            is_hybrid=True,
            use_mla=False,
            dtype=torch.bfloat16,
            supports_kv_cache_grouping=False,
            hf_config=SimpleNamespace(),
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            user_specified_block_size=True,
            cache_dtype="auto",
            enable_prefix_caching=True,
            prefix_cache_retention_interval=0,
            prefix_match_unit=None,
            decouple_ssm_kv_pages=decoupled,
            ssm_state_pool_checkpoint_slots=None,
            ssm_state_pool_memory_fraction=None,
            mamba_block_size=block_size,
            mamba_page_size_padded=None,
            kv_cache_dtype_skip_layers=[],
            num_gpu_blocks_override=None,
            enable_extensible_kv_cache=False,
            resolved_gpu_memory_utilization=0.9,
            kv_cache_layout=layout.name,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=8,
            max_num_batched_tokens=2048,
            disable_hybrid_kv_cache_manager=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            world_size=1,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        device_config=SimpleNamespace(device_type="cuda"),
        speculative_config=None,
        kv_transfer_config=None,
        max_in_flight_tokens=2048,
        num_reprefillable_tokens=0,
    )


def _random_layers(rng: random.Random, block_size: int, with_mamba: bool):
    kinds = rng.choice([["full"], ["full", "swa"], ["swa"], ["full", "swa", "swa2"]])
    if with_mamba:
        kinds = [*kinds, "mamba"]
    layers: dict[str, KVCacheLayerConfig] = {}
    for kind in kinds:
        for _ in range(rng.randrange(1, 5)):
            name = f"model.layers.{len(layers)}.{kind}"
            if kind == "full":
                layers[name] = new_kv_cache_layer(
                    block_size=block_size, num_kv_heads=rng.choice([1, 2])
                )
            elif kind == "mamba":
                layers[name] = new_mamba_layer(block_size=block_size)
            else:
                window = block_size * (4 if kind == "swa" else 8)
                layers[name] = new_sliding_window_layer(
                    sliding_window=window, block_size=block_size
                )
    return layers


@pytest.mark.parametrize("seed", range(16))
def test_upstream_materialization_matches_pool_builder(seed):
    """With every group holding layers on this worker, upstream's tensor
    layout equals the fork's per-pool builder."""
    rng = random.Random(seed)
    block_size = rng.choice([16, 32, 64])
    layout = rng.choice([KVCacheLayout.LBNHC, KVCacheLayout.BLNHC])
    config = _planning_config(block_size, layout, decoupled=False)
    groups = planning.get_kv_cache_groups(
        config, _random_layers(rng, block_size, with_mamba=rng.random() < 0.5)
    )
    assert all(group.kv_cache_specs for group in groups)
    builder = get_kv_cache_config_builder(config)
    for num_blocks in (2, 37):
        kv_cache_config = planning.get_kv_cache_config_from_groups(
            config, groups, num_blocks
        )
        assert kv_cache_config.kv_cache_tensors == (
            planning._build_pool_kv_cache_tensors(groups, num_blocks, layout)
        )
    assert planning._max_memory_usage_bytes_from_groups(
        builder, config, groups
    ) == planning._max_memory_usage_bytes_by_pool(builder, config, groups)


@pytest.mark.parametrize("seed", range(16))
def test_decoupled_groups_are_each_kinds_own_groups(seed):
    """The decoupled split groups the attention layers and the (compact) SSM
    layers as upstream groups each set on its own, the latter in the SSM pool."""
    rng = random.Random(seed)
    block_size = rng.choice([16, 32, 64])
    layout = KVCacheLayout.LBNHC
    layers = _random_layers(rng, block_size, with_mamba=True)
    plain = _planning_config(block_size, layout, decoupled=False)
    decoupled = _planning_config(block_size, layout, decoupled=True)
    attn = {k: v for k, v in layers.items() if not isinstance(v.spec, MambaSpec)}
    ssm = {k: v for k, v in layers.items() if isinstance(v.spec, MambaSpec)}
    expected = planning.get_kv_cache_groups(plain, attn) + [
        replace(group, ssm_state_pool=True)
        for group in planning.get_kv_cache_groups(plain, ssm)
    ]
    assert planning.get_kv_cache_groups(decoupled, layers) == expected
