# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The coordinator runs upstream's code unless a fork feature is active: the
upstream paths must agree with the fork implementations they stand in for."""

import random

import pytest

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config_hybrid_model,
    make_kv_cache_config_three_types,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import init_none_hash

BLOCK_SIZE = 16


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


def _ids(groups):
    return [[block.block_id for block in group] for group in groups]


def _populated_manager(config, seed: int):
    """A manager whose prefix cache holds several overlapping prompts, some
    freed (evictable) and some still running."""
    rng = random.Random(seed)
    manager = make_kv_cache_manager(
        config, max_model_len=4096, enable_caching=True, hash_block_size=BLOCK_SIZE
    )
    prefixes = [
        [rng.randrange(50) for _ in range(rng.randrange(1, 9) * BLOCK_SIZE)]
        for _ in range(4)
    ]
    requests = []
    for i in range(12):
        tokens = list(rng.choice(prefixes))[: rng.randrange(1, 9) * BLOCK_SIZE]
        tokens += [rng.randrange(50, 90) for _ in range(rng.randrange(1, BLOCK_SIZE))]
        request = make_request(str(i), tokens, BLOCK_SIZE, sha256)
        blocks, hit, *_ = manager.get_computed_blocks(request)
        if manager.allocate_slots(request, request.num_tokens - hit, hit, blocks):
            request.num_computed_tokens = request.num_tokens
            requests.append(request)
        if requests and rng.random() < 0.4:
            manager.free(requests.pop(rng.randrange(len(requests))))
    return manager, prefixes, rng, requests


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("second", ["sliding_window", "three_types_swa"])
def test_hybrid_lookup_without_mamba_matches_fork_impl(second, seed):
    """Without Mamba groups, upstream's fixed-point lookup (plus clearing
    unretained hits on a zero-length hit) equals `_find_longest_cache_hit_impl`."""
    config = (
        make_kv_cache_config_hybrid_model(BLOCK_SIZE, 240, 2)
        if second == "sliding_window"
        else make_kv_cache_config_three_types(BLOCK_SIZE, 240, "sliding_window")
    )
    manager, prefixes, rng, _ = _populated_manager(config, seed)
    coordinator = manager.coordinator
    assert isinstance(coordinator, HybridKVCacheCoordinator)
    for i in range(40):
        tokens = list(rng.choice(prefixes))[: rng.randrange(0, 9) * BLOCK_SIZE]
        tokens += [rng.randrange(50, 90) for _ in range(rng.randrange(1, BLOCK_SIZE))]
        request = make_request(f"probe{i}", tokens, BLOCK_SIZE, sha256)
        max_length = rng.randrange(request.num_tokens)
        blocks, hit, uncached = coordinator.find_longest_cache_hit(
            request.block_hashes, max_length
        )
        _, _, fork_blocks, fork_hit, fork_uncached = (
            coordinator._find_longest_cache_hit_impl(request.block_hashes, max_length)
        )
        assert (hit, uncached) == (fork_hit, fork_uncached)
        assert _ids(blocks) == _ids(fork_blocks)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("config_name", ["swa", "mamba", "swa_mamba"])
def test_block_count_without_ssm_pool_matches_per_pool_count(config_name, seed):
    """Without a decoupled SSM pool or an external Mamba state to reserve,
    upstream's block count equals the fork's per-pool count of the device pool."""
    config = {
        "swa": lambda: make_kv_cache_config_hybrid_model(BLOCK_SIZE, 240, 2),
        "mamba": lambda: make_kv_cache_config_hybrid_model(BLOCK_SIZE, 240, 2, "mamba"),
        "swa_mamba": lambda: make_kv_cache_config_three_types(BLOCK_SIZE, 240),
    }[config_name]()
    manager, _, rng, requests = _populated_manager(config, seed)
    coordinator = manager.coordinator
    assert coordinator.ssm_block_pool is None
    assert requests
    for request in requests:
        computed = request.num_computed_tokens
        for _ in range(6):
            num_tokens = computed + rng.randrange(1, 4 * BLOCK_SIZE)
            kwargs = dict(
                request_id=request.request_id,
                num_tokens=num_tokens,
                new_computed_blocks=tuple([] for _ in coordinator.single_type_managers),
                num_encoder_tokens=0,
                total_computed_tokens=computed,
                num_local_computed_tokens=computed,
                num_tokens_main_model=num_tokens,
                apply_admission_cap=rng.random() < 0.5,
                prefill_end=request.num_prompt_tokens,
                num_prompt_tokens=request.num_prompt_tokens,
            )
            by_pool = coordinator.get_num_blocks_to_allocate_by_pool(**kwargs)
            assert (
                coordinator.get_num_blocks_to_allocate(**kwargs)
                == by_pool[coordinator.block_pool]
            )
