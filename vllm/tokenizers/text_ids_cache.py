# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import regex as re

# About 14M ids (18 bytes each in agent sessions) per API server process.
DEFAULT_MAX_BYTES = 1 << 28


class TextIdsCache:
    """LRU memo of a text encoder, bounded by the size of the texts and ids.

    A multi-turn conversation is re-sent whole every turn; when its texts
    between special tokens are encoded independently, the ids of the texts
    that did not change are looked up instead of encoded again.

    Deep copies share the instance, so the renderer's pool of tokenizer copies
    shares one cache. Pickling gives an empty cache.
    """

    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self._bytes = 0
        # One int object per token id, shared by all cached ids.
        self._ints: dict[int, int] = {}
        self._lock = threading.Lock()

    def __deepcopy__(self, memo: dict) -> "TextIdsCache":
        return self

    def __reduce__(self):
        return type(self), (self.max_bytes,)

    def encode(
        self,
        texts: Sequence[str],
        encode_batch: Callable[[list[str]], list[list[int]]],
    ) -> list[tuple[int, ...]]:
        """Return the ids of each text; `encode_batch` encodes the missing ones."""
        with self._lock:
            found = list(map(self._entries.get, texts))
            for text, ids in zip(texts, found):
                if ids is not None:
                    self._entries.move_to_end(text)
        missing = list(
            dict.fromkeys(text for text, ids in zip(texts, found) if ids is None)
        )
        if not missing:
            return found  # type: ignore[return-value]

        raw_encoded = encode_batch(missing)
        with self._lock:
            intern = self._ints.setdefault
            encoded = {
                text: tuple(map(intern, ids, ids))
                for text, ids in zip(missing, raw_encoded)
            }
            for text, ids in encoded.items():
                entry_bytes = _size(text, ids)
                if entry_bytes <= self.max_bytes and text not in self._entries:
                    self._entries[text] = ids
                    self._bytes += entry_bytes
            while self._entries and self._bytes > self.max_bytes:
                self._bytes -= _size(*self._entries.popitem(last=False))
        return [encoded[t] if ids is None else ids for t, ids in zip(texts, found)]


def _size(text: str, ids: tuple[int, ...]) -> int:
    return sys.getsizeof(text) + sys.getsizeof(ids)


def compile_added_tokens_pattern(tokens: Sequence[str]) -> re.Pattern[str]:
    """Compile a radix-trie regex matching the leftmost-longest added token.

    The match is the single capture group so `split` preserves matched added
    tokens at odd indices and plain-text regions at even indices.
    """
    if not tokens:
        return re.compile("(?!)")
    trie: dict[str, Any] = {}
    for token in tokens:
        node = trie
        for char in token:
            node = node.setdefault(char, {})
        node[""] = None

    def build(node: dict[str, Any]) -> str:
        prefix: list[str] = []
        while len(node) == 1 and "" not in node:
            char, child = next(iter(node.items()))
            prefix.append(char)
            node = child
        head = re.escape("".join(prefix))
        branches = [re.escape(ch) + build(child) for ch, child in node.items() if ch]
        if not branches:
            return head
        body = branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"
        if "" in node:
            return f"{head}(?:{body})?" if len(branches) == 1 else f"{head}{body}?"
        return f"{head}{body}"

    return re.compile(f"({build(trie)})")
