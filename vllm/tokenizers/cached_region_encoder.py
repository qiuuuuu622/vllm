# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from typing import Any

import tokenizers
from transformers import PreTrainedTokenizerBase, TokenizersBackend

from .hf import ThreadSafeHFTokenizerMixin
from .text_ids_cache import TextIdsCache, compile_added_tokens_pattern

_SPLIT_INVARIANT_PRE_TOKENIZERS = frozenset(
    {
        "BertPreTokenizer",
        "CharDelimiterSplit",
        "Digits",
        "Punctuation",
        "Split",
        "UnicodeScripts",
        "Whitespace",
        "WhitespaceSplit",
    }
)


def _is_pre_tokenizer_split_invariant(pre_tok: dict[str, Any] | None) -> bool:
    if pre_tok is None:
        return True
    ptype = pre_tok.get("type")
    if ptype == "Sequence":
        sub = pre_tok.get("pretokenizers")
        return isinstance(sub, list) and all(
            _is_pre_tokenizer_split_invariant(item) for item in sub
        )
    if ptype == "ByteLevel":
        return True
    if ptype == "Metaspace":
        return pre_tok.get("prepend_scheme", "always") in ("always", "never")
    return ptype in _SPLIT_INVARIANT_PRE_TOKENIZERS


def _extract_template_tokens(
    single: Any, special_tokens: Any
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    if not isinstance(single, list) or not isinstance(special_tokens, dict):
        return None
    prefix: list[int] = []
    suffix: list[int] = []
    seen_seq = False
    for item in single:
        if not isinstance(item, dict) or len(item) != 1:
            return None
        if "Sequence" in item:
            seq = item["Sequence"]
            if seen_seq or not isinstance(seq, dict) or seq.get("id") != "A":
                return None
            seen_seq = True
        elif "SpecialToken" in item:
            sp = item["SpecialToken"]
            entry = special_tokens.get(sp.get("id")) if isinstance(sp, dict) else None
            if not isinstance(entry, dict) or not isinstance(entry.get("ids"), list):
                return None
            (suffix if seen_seq else prefix).extend(int(t) for t in entry["ids"])
        else:
            return None
    return (tuple(prefix), tuple(suffix)) if seen_seq else None


def _extract_post_processor_tokens(
    post_proc: dict[str, Any] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Return `(prefix_ids, suffix_ids)` added when `add_special_tokens=True`."""
    if post_proc is None or post_proc.get("type") == "ByteLevel":
        return (), ()
    ptype = post_proc.get("type")
    if ptype in ("BertProcessing", "RobertaProcessing"):
        cls_tok, sep_tok = post_proc.get("cls"), post_proc.get("sep")
        if (
            isinstance(cls_tok, list)
            and len(cls_tok) == 2
            and isinstance(sep_tok, list)
            and len(sep_tok) == 2
        ):
            return (int(cls_tok[1]),), (int(sep_tok[1]),)
        return None
    if ptype == "TemplateProcessing":
        return _extract_template_tokens(
            post_proc.get("single"), post_proc.get("special_tokens")
        )
    if ptype == "Sequence":
        processors = post_proc.get("processors")
        if not isinstance(processors, list):
            return None
        prefix_ids: tuple[int, ...] = ()
        suffix_ids: tuple[int, ...] = ()
        for sub in processors:
            extracted = _extract_post_processor_tokens(sub)
            if extracted is None:
                return None
            prefix_ids = extracted[0] + prefix_ids
            suffix_ids = suffix_ids + extracted[1]
        return prefix_ids, suffix_ids
    return None


def _uses_standard_hf_methods(tokenizer: Any, method_names: tuple[str, ...]) -> bool:
    for cls in type(tokenizer).__mro__:
        if cls in (TokenizersBackend, PreTrainedTokenizerBase):
            return True
        if issubclass(cls, ThreadSafeHFTokenizerMixin):
            continue
        if any(name in cls.__dict__ for name in method_names):
            return False
    return False


def _extract_added_vocab(added_tokens: Any) -> dict[str, int] | None:
    if not added_tokens:
        return None
    added_vocab: dict[str, int] = {}
    for item in added_tokens:
        content = item.get("content")
        if (
            not content
            or item.get("single_word")
            or item.get("lstrip")
            or item.get("rstrip")
            or item.get("normalized")
        ):
            return None
        tid = int(item["id"])
        if content in added_vocab and added_vocab[content] != tid:
            return None
        added_vocab[content] = tid
    return added_vocab


class CachedRegionEncoder:
    """Split-on-added-tokens encoder backed by `TextIdsCache` for HF fast tokenizers.

    Added tokens with `normalized=False` and no boundary modifiers act as hard
    barriers in HuggingFace `tokenizers`: each intervening text region is
    normalized, pre-tokenized, and encoded independently, so caching region
    token IDs produces output identical to full-string tokenization.
    """

    def __init__(
        self,
        backend: tokenizers.Tokenizer,
        plain: tokenizers.Tokenizer,
        added_vocab: dict[str, int],
        special_prefix: tuple[int, ...],
        special_suffix: tuple[int, ...],
        *,
        supports_chat_template_fast_path: bool,
        cache: TextIdsCache | None = None,
    ) -> None:
        self._backend = backend
        self._vocab_size = backend.get_vocab_size(with_added_tokens=True)
        self._plain = plain
        self.added_vocab = added_vocab
        self.special_prefix = special_prefix
        self.special_suffix = special_suffix
        self.supports_chat_template_fast_path = supports_chat_template_fast_path
        self.cache = TextIdsCache() if cache is None else cache
        self._pattern = compile_added_tokens_pattern(list(added_vocab))
        self._first_chars = tuple(dict.fromkeys(tok[0] for tok in added_vocab))

    @classmethod
    def try_from_tokenizer(
        cls, tokenizer: Any, cache: TextIdsCache | None = None
    ) -> CachedRegionEncoder | None:
        """Build a `CachedRegionEncoder` if `tokenizer` is split-invariant."""
        if not isinstance(
            tokenizer, TokenizersBackend
        ) or not _uses_standard_hf_methods(
            tokenizer, ("__call__", "_encode_plus", "_batch_encode_plus")
        ):
            return None
        backend = getattr(tokenizer, "_tokenizer", None)
        if not isinstance(backend, tokenizers.Tokenizer) or getattr(
            backend, "encode_special_tokens", False
        ):
            return None

        spec = json.loads(backend.to_str())
        model = spec.get("model")
        if (
            not isinstance(model, dict)
            or model.get("dropout") is not None
            or not _is_pre_tokenizer_split_invariant(spec.get("pre_tokenizer"))
        ):
            return None
        post_tokens = _extract_post_processor_tokens(spec.get("post_processor"))
        added_vocab = _extract_added_vocab(spec.get("added_tokens"))
        if post_tokens is None or added_vocab is None:
            return None

        plain_spec = {**spec, "added_tokens": [], "truncation": None, "padding": None}
        try:
            plain = tokenizers.Tokenizer.from_str(json.dumps(plain_spec))
        except Exception:
            return None

        return cls(
            backend=backend,
            plain=plain,
            added_vocab=added_vocab,
            special_prefix=post_tokens[0],
            special_suffix=post_tokens[1],
            supports_chat_template_fast_path=_uses_standard_hf_methods(
                tokenizer, ("apply_chat_template",)
            ),
            cache=cache,
        )

    def _split(self, text: str) -> list[str]:
        if any(ch in text for ch in self._first_chars):
            return self._pattern.split(text)
        return [text]

    def _encode_plain(self, texts: list[str]) -> list[list[int]]:
        return [
            enc.ids
            for enc in self._plain.encode_batch_fast(texts, add_special_tokens=False)
        ]

    def _encode_pieces(self, pieces: list[str]) -> list[int]:
        if len(pieces) == 1:
            text = pieces[0]
            if not text:
                return []
            return list(self.cache.encode([text], self._encode_plain)[0])
        regions = pieces[0::2]
        special_ids = map(self.added_vocab.__getitem__, pieces[1::2])
        non_empty = [r for r in regions if r]
        encoded = (
            iter(self.cache.encode(non_empty, self._encode_plain))
            if non_empty
            else None
        )
        ids: list[int] = []
        for region, special_id in zip(regions, special_ids):
            if region:
                ids.extend(next(encoded))  # type: ignore[arg-type]
            ids.append(special_id)
        if regions[-1]:
            ids.extend(next(encoded))  # type: ignore[arg-type]
        return ids

    def _finalize_ids(
        self,
        ids: list[int],
        *,
        add_special_tokens: bool,
        truncation: bool,
        max_length: int | None,
        truncation_side: str,
    ) -> list[int]:
        prefix = self.special_prefix if add_special_tokens else ()
        suffix = self.special_suffix if add_special_tokens else ()
        if truncation and max_length is not None:
            keep = max_length - len(prefix) - len(suffix)
            if keep >= 0 and len(ids) > keep:
                ids = (
                    []
                    if keep == 0
                    else (ids[-keep:] if truncation_side == "left" else ids[:keep])
                )
        return [*prefix, *ids, *suffix] if (prefix or suffix) else ids

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        truncation_side: str = "right",
    ) -> list[int]:
        """Encode `text` by caching plain-text regions between added tokens."""
        return self._finalize_ids(
            self._encode_pieces(self._split(text)),
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            max_length=max_length,
            truncation_side=truncation_side,
        )

    def try_encode(
        self,
        tokenizer: Any,
        text: str,
        *,
        add_special_tokens: bool = False,
        truncation: bool | str | None = False,
        max_length: int | None = None,
        require_split: bool = False,
    ) -> list[int] | None:
        """Encode `text` when runtime tokenizer settings match cached assumptions."""
        if (
            getattr(tokenizer, "split_special_tokens", False)
            or getattr(self._backend, "encode_special_tokens", False)
            or self._backend.get_vocab_size(with_added_tokens=True) != self._vocab_size
        ):
            return None
        if truncation in (False, None, "do_not_truncate"):
            do_truncate = False
        elif truncation in (True, "longest_first"):
            if (
                isinstance(max_length, bool)
                or not isinstance(max_length, int)
                or max_length < 0
            ):
                return None
            do_truncate = True
        else:
            return None
        truncation_side = getattr(tokenizer, "truncation_side", "right")
        if truncation_side not in ("left", "right"):
            return None

        pieces = self._split(text)
        if require_split and len(pieces) == 1:
            return None
        return self._finalize_ids(
            self._encode_pieces(pieces),
            add_special_tokens=add_special_tokens,
            truncation=do_truncate,
            max_length=max_length,
            truncation_side=truncation_side,
        )
