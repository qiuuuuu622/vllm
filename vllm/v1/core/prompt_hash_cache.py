# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block hashes of recent prompts, reused for the prefix a new prompt shares."""

import sys
import threading
from array import array
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.engine import EngineCoreRequest

# Tokens compared per step, so a prompt diverging early costs one step.
_COMPARE_CHUNK = 1 << 16
_MAX_CANDIDATES = 32
_MAX_TOKENS = 1 << 24

_MMItem = tuple[str | None, int, int]


@dataclass(slots=True, eq=False)
class _Prompt:
    key: tuple
    token_ids: np.ndarray
    block_hashes: list[BlockHash]
    mm_items: tuple[_MMItem, ...]


@dataclass(slots=True)
class PromptMatch:
    """The reusable hashes, and the cached prompt the new one fully extends."""

    block_hashes: list[BlockHash] | None
    extended: _Prompt | None


class PromptBlockHashCache:
    """LRU of recently hashed prompts and their block hashes.

    A multi-turn conversation resends its previous prompt as a prefix. Block
    hashes chain over the tokens and extra keys, so the blocks within the
    longest prefix a new prompt shares with a cached one, in tokens and in
    multimodal items, keep the cached hashes and only the rest are hashed.
    Prompts are bucketed by their first block and the request-wide extra keys
    (LoRA, cache salt); prompts with embeddings are not cached.
    """

    def __init__(
        self,
        hash_block_size: int,
        num_lookahead_tokens: int,
        max_tokens: int = _MAX_TOKENS,
    ) -> None:
        self.hash_block_size = hash_block_size
        self.num_lookahead_tokens = num_lookahead_tokens
        self.max_tokens = max_tokens
        self._prompts: OrderedDict[int, _Prompt] = OrderedDict()
        self._buckets: dict[tuple, list[_Prompt]] = {}
        self._num_tokens = 0
        self._lock = threading.Lock()

    def lookup(self, request: EngineCoreRequest) -> PromptMatch:
        """The cached hashes of the request's longest shared prompt prefix."""
        key = self._key(request)
        with self._lock:
            candidates = self._buckets.get(key, ())[-_MAX_CANDIDATES:] if key else ()
        if not candidates:
            return PromptMatch(None, None)
        token_ids = _as_int32(request.prompt_token_ids)
        mm_items = _mm_items(request)
        best, best_tokens = None, 0
        for prompt in reversed(candidates):
            shared = min(
                _common_prefix(token_ids, prompt.token_ids),
                _mm_limit(mm_items, prompt.mm_items),
            )
            if shared > best_tokens:
                best, best_tokens = prompt, shared
        if best is None:
            return PromptMatch(None, None)
        with self._lock:
            if id(best) in self._prompts:
                self._prompts.move_to_end(id(best))
        num_blocks = min(
            len(best.block_hashes),
            (best_tokens - self.num_lookahead_tokens) // self.hash_block_size,
        )
        extended = best if best_tokens == len(best.token_ids) else None
        return PromptMatch(best.block_hashes[:num_blocks] or None, extended)

    def add(
        self,
        request: EngineCoreRequest,
        block_hashes: list[BlockHash],
        match: PromptMatch,
    ) -> None:
        """Cache a hashed prompt in place of the cached prompt it extends."""
        key = self._key(request)
        if key is None or not block_hashes:
            return
        prompt = _Prompt(
            key,
            _as_int32(request.prompt_token_ids),
            list(block_hashes),
            _mm_items(request),
        )
        with self._lock:
            if match.extended is not None and id(match.extended) in self._prompts:
                self._remove(match.extended)
            self._prompts[id(prompt)] = prompt
            self._buckets.setdefault(key, []).append(prompt)
            self._num_tokens += len(prompt.token_ids)
            while self._num_tokens > self.max_tokens:
                self._remove(next(iter(self._prompts.values())))

    def _key(self, request: EngineCoreRequest) -> tuple | None:
        token_ids = request.prompt_token_ids
        if (
            token_ids is None
            or request.prompt_embeds is not None
            or len(token_ids) < self.hash_block_size + self.num_lookahead_tokens
        ):
            return None
        lora = request.lora_request
        return (
            _as_int32(token_ids[: self.hash_block_size]).tobytes(),
            None if lora is None else (lora.lora_name, lora.lora_path),
            request.cache_salt,
        )

    def _remove(self, prompt: _Prompt) -> None:
        del self._prompts[id(prompt)]
        bucket = self._buckets[prompt.key]
        bucket.remove(prompt)
        if not bucket:
            del self._buckets[prompt.key]
        self._num_tokens -= len(prompt.token_ids)


def _as_int32(token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
    """An int32 array of the ids that no caller mutates."""
    if isinstance(token_ids, array):
        return np.frombuffer(token_ids, dtype=np.int32).copy()
    return np.asarray(token_ids, dtype=np.int32)


def _mm_items(request: EngineCoreRequest) -> tuple[_MMItem, ...]:
    return tuple(
        (f.identifier, f.mm_position.offset, f.mm_position.length)
        for f in request.mm_features or ()
    )


def _common_prefix(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    for start in range(0, n, _COMPARE_CHUNK):
        stop = min(n, start + _COMPARE_CHUNK)
        diff = np.flatnonzero(a[start:stop] != b[start:stop])
        if diff.size:
            return start + int(diff[0])
    return n


def _mm_limit(a: tuple[_MMItem, ...], b: tuple[_MMItem, ...]) -> int:
    """Tokens before the first item that the two prompts do not share.

    A block's extra keys name the items overlapping it, so blocks before that
    item have the same extra keys in both prompts.
    """
    for x, y in zip(a, b):
        if x != y:
            return min(x[1], y[1])
    if len(a) != len(b):
        return (a if len(a) > len(b) else b)[min(len(a), len(b))][1]
    return sys.maxsize
