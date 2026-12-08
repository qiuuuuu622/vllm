# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse of a recent prompt's block hashes for the prefix a new prompt shares."""

import numpy as np
import pytest

from vllm import SamplingParams
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.prompt_hash_cache import PromptBlockHashCache
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

BLOCK = 4
PREVIOUS = list(range(100, 140))


def _request(
    ids=PREVIOUS, *, items=(), cache_salt=None, lora=None
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="r",
        prompt_token_ids=np.asarray(ids, dtype=np.int32),
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=identifier,
                mm_position=PlaceholderRange(offset=offset, length=length),
            )
            for identifier, offset, length in items
        ]
        or None,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=lora,
        cache_salt=cache_salt,
        data_parallel_rank=None,
    )


def _hash(cache: PromptBlockHashCache, hasher, request) -> tuple[list, int]:
    """Hash a prompt as EngineCore does; also return how many blocks it reused."""
    match = cache.lookup(request)
    reused = len(match.block_hashes or ())
    req = Request.from_engine_core_request(request, hasher, match.block_hashes)
    cache.add(request, req.block_hashes, match)
    return req.block_hashes, reused


_LORA = LoRARequest("a", 1, "/a")
_ITEM = ("img-a", 8, 6)


@pytest.mark.parametrize("lookahead", [0, 1])
@pytest.mark.parametrize(
    ("previous", "current", "shared_tokens"),
    [
        ({}, {"ids": [*PREVIOUS, *range(10)]}, len(PREVIOUS)),
        ({}, {"ids": [*PREVIOUS[:17], 7, *PREVIOUS[18:]]}, 17),
        ({"items": [_ITEM]}, {"items": [_ITEM, ("img-b", 30, 4)]}, 30),
        ({"items": [_ITEM]}, {"items": [("img-x", 8, 6)]}, 8),
        ({"cache_salt": "x"}, {"cache_salt": "y"}, 0),
        ({"lora": _LORA}, {}, 0),
    ],
    ids=[
        "next_turn",
        "edited_history",
        "new_item",
        "other_item",
        "other_cache_salt",
        "other_lora",
    ],
)
def test_reused_hashes_equal_cold_hashes(lookahead, previous, current, shared_tokens):
    """Only blocks hashed over the shared tokens and items are reused, so the
    result always equals hashing the prompt from scratch."""
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK, sha256, lookahead)
    cache = PromptBlockHashCache(BLOCK, lookahead)
    _hash(cache, hasher, _request(**previous))
    request = _request(**current)

    hashes, reused = _hash(cache, hasher, request)

    assert reused == max(0, shared_tokens - lookahead) // BLOCK
    assert hashes == Request.from_engine_core_request(request, hasher).block_hashes


def test_cache_keeps_the_extending_prompt_within_its_token_budget():
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK, sha256)
    cache = PromptBlockHashCache(BLOCK, 0, max_tokens=100)
    _hash(cache, hasher, _request(PREVIOUS))
    extended = [*PREVIOUS, *range(20)]
    _hash(cache, hasher, _request(extended))
    assert cache._num_tokens == len(extended)

    _hash(cache, hasher, _request(range(500, 545)))
    assert cache._num_tokens == 45
    assert cache.lookup(_request(extended)).block_hashes is None
