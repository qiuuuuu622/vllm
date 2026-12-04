# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import functools
import json
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import regex as re
import tokenizers
from transformers import TokenizersBackend

from vllm.renderers.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    encode_messages,
    parse_tool_call_arguments,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike
from .text_ids_cache import TextIdsCache

# As in deepseek-recipe, every added token in client text is plain text; images
# come from image parts. Escaped text is wrapped in per-call sentinels.
_ESCAPE_OPEN = "\ue000"
_ESCAPE_CLOSE = "\ue001"
# Message keys the encoder reads that no client may set.
_ENCODER_KEYS = ("content_blocks", "updated_tools", "wo_eos", "_tool_references")

# As in deepseek-recipe, the only special tokens that assistant content and
# reasoning content can contain are the grounding tokens; every other added
# token there is plain text.
_ASSISTANT_SPECIAL_TOKENS = frozenset(
    {
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    }
)


def _make_escape(
    added_tokens_re: re.Pattern[str], first_chars: frozenset[str], nonce: str
) -> Callable[[Any], Any]:
    prefix = f"{_ESCAPE_OPEN}{nonce}:"

    def escape(text: Any) -> Any:
        if text is not None and not isinstance(text, str):
            raise ValueError(f"DeepSeek V4.1 expects text, got {type(text).__name__}")
        # A text without the first character of any added token has no match.
        if text is None or not any(char in text for char in first_chars):
            return text
        return added_tokens_re.sub(
            lambda m: f"{prefix}{m.group(0)}{_ESCAPE_CLOSE}", text
        )

    return escape


def _escape_deep(value: Any, escape: Callable[[Any], Any]) -> Any:
    """Escape every key and string of a JSON-like value."""
    if isinstance(value, dict):
        return {
            _escape_deep(k, escape): _escape_deep(v, escape) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_escape_deep(v, escape) for v in value]
    return escape(value) if isinstance(value, str) else value


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
    escape: Callable[[Any], Any],
    escape_assistant: Callable[[Any], Any],
) -> list[dict[str, Any]]:
    # vLLM additions to the reference: Responses API part types, image_pil,
    # tool_reference, and ValueError (400) instead of the reference's asserts.
    # A tool_reference renders as the tool name; `_add_updated_tool_schemas`
    # lists the referenced tools after the user turn.
    # Each message is a new dict whose nested values are shared with the
    # request: values the encoder escapes or rewrites are replaced, never
    # modified.
    result: list[dict[str, Any]] = []
    image_idx = 0
    for original_message in messages:
        content = original_message.get("content")
        if isinstance(content, Iterator):
            content = original_message["content"] = list(content)
        message: dict[str, Any] = {
            key: value
            for key, value in original_message.items()
            if key not in _ENCODER_KEYS
        }
        result.append(message)
        image_indices = message["_image_indices"] = []
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]

        # Assistant text keeps the grounding tokens, as in deepseek-recipe.
        text_escape = escape_assistant if role == "assistant" else escape
        if "reasoning_content" in message:
            message["reasoning_content"] = text_escape(message["reasoning_content"])
        if isinstance(content, list):
            parts = []
            tool_references = []
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    parts.append(text_escape(block.get("text", "")))
                elif part_type in (
                    "image_url",
                    "input_image",
                    "image_pil",
                    "image_embeds",
                ):
                    parts.append(IMAGE_PLACEHOLDER)
                    image_indices.append(image_idx)
                    image_idx += 1
                elif part_type == "tool_reference":
                    parts.append(escape(block.get("name", "")))
                    tool_references.append(block.get("name", ""))
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = "\n\n".join(parts)
            if tool_references:
                message["_tool_references"] = tool_references
        elif content is not None:
            message["content"] = text_escape(content)
        if message.get("tool_calls"):
            message["tool_calls"] = [
                _escape_tool_call(tool_call, escape)
                for tool_call in message["tool_calls"]
            ]

    return result


def _escape_tool_call(
    tool_call: dict[str, Any], escape: Callable[[Any], Any]
) -> dict[str, Any]:
    """Tool call names and arguments are plain text for every token."""
    function = tool_call["function"]
    return {
        **tool_call,
        "function": {
            **function,
            "name": escape(function.get("name")),
            # The same parsing as the encoder, so what it renders is escaped.
            "arguments": _escape_deep(
                parse_tool_call_arguments(function.get("arguments")), escape
            ),
        },
    }


def _is_deferred(tool: dict[str, Any]) -> bool:
    return bool(
        tool.get("defer_loading") or tool.get("function", {}).get("defer_loading")
    )


def _tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    function = {
        k: v
        for k, v in tool["function"].items()
        if k != "defer_loading" and v is not None
    }
    return {"type": "function", "function": function}


def _add_updated_tool_schemas(
    conversation: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Like deepseek-recipe, follow each user turn whose tool results reference
    tools with a system turn listing those tools' schemas, in reference order."""
    tools_by_name = {tool["function"]["name"]: tool for tool in tools or []}
    result: list[dict[str, Any]] = []
    referenced: list[dict[str, Any]] = []
    for message, next_message in zip(conversation, [*conversation[1:], {}]):
        result.append(message)
        names = message.pop("_tool_references", [])
        # Without tools (e.g. tool_choice "none"), references stay unlisted.
        for name in names if tools else []:
            if name not in tools_by_name:
                raise ValueError(f"tool_reference {name!r} not found in tools")
            referenced.append(_tool_schema(tools_by_name[name]))
        if referenced and next_message.get("role") not in ("user", "tool"):
            result.append(
                {"role": "system", "content": "", "updated_tools": referenced}
            )
            referenced = []
    return result


def _compile_added_tokens_pattern(tokens: list[str]) -> re.Pattern[str]:
    """Match the longest added token at each position using shared prefixes.

    The match is the pattern's only group, so `split` keeps the tokens.
    """
    if not tokens:
        return re.compile("(?!)")

    trie: dict[str, Any] = {}
    for token in tokens:
        node = trie
        for char in token:
            node = node.setdefault(char, {})
        node[""] = {}  # End of a token, even if the node has children.

    def build(node: dict[str, Any]) -> str:
        branches = [
            re.escape(char) + build(child) for char, child in node.items() if char
        ]
        if not branches:
            return ""
        if "" in node:
            # Prefer a longer token before falling back to this prefix.
            return f"(?:{'|'.join(branches)})?"
        return branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"

    return re.compile(f"({build(trie)})")


def _split_special_tokens(
    prompt: str,
    sentinel_re: re.Pattern[str] | None,
    added_tokens_re: re.Pattern[str],
    added_vocab: dict[str, int],
) -> tuple[list[str], list[int]]:
    """Split a prompt at its special tokens, the added tokens outside the
    escape sentinels (even split parts).

    Returns the plain-text regions around the special tokens and their ids.
    """
    regions: list[str] = []
    special_ids: list[int] = []
    run: list[str] = []
    parts = sentinel_re.split(prompt) if sentinel_re else [prompt]
    for index, part in enumerate(parts):
        if index % 2:  # Escaped text.
            run.append(part)
            continue
        pieces = added_tokens_re.split(part)
        run.append(pieces[0])
        if len(pieces) > 1:
            regions.append("".join(run))
            regions.extend(pieces[2:-1:2])
            special_ids.extend(map(added_vocab.__getitem__, pieces[1::2]))
            run = [pieces[-1]]
    regions.append("".join(run))
    return regions, special_ids


def get_deepseek_v41_tokenizer(
    tokenizer: HfTokenizer, ids_cache: TextIdsCache | None = None
) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()
    cache = TextIdsCache() if ids_cache is None else ids_cache

    added_tokens_re = _compile_added_tokens_pattern(list(added_vocab))
    assistant_tokens_re = _compile_added_tokens_pattern(
        [t for t in added_vocab if t not in _ASSISTANT_SPECIAL_TOKENS]
    )
    first_chars = frozenset(token[0] for token in added_vocab)

    @functools.cache
    def plain_tokenizer() -> tokenizers.Tokenizer:
        # A copy of the backend without the added vocabulary, so reserved
        # tokens in a text are encoded as the ordinary text they spell, as in
        # deepseek-recipe.
        backend = getattr(tokenizer, "_tokenizer", None)
        if backend is None:
            raise RuntimeError(
                "DeepSeek V4.1 needs a tokenizers-backed tokenizer to encode "
                "reserved tokens in text as plain text"
            )
        spec = json.loads(backend.to_str())
        spec["added_tokens"] = []
        spec["truncation"] = None
        spec["padding"] = None
        return tokenizers.Tokenizer.from_str(json.dumps(spec))

    def encode_plain(texts: list[str]) -> list[list[int]]:
        encodings = plain_tokenizer().encode_batch_fast(texts, add_special_tokens=False)
        return [encoding.ids for encoding in encodings]

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            image_order: list[int] | None = None,
            **kwargs,
        ) -> str | list[int]:
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            nonce = uuid.uuid4().hex
            escape = _make_escape(added_tokens_re, first_chars, nonce)
            conversation = _normalize_messages(
                messages, escape, _make_escape(assistant_tokens_re, first_chars, nonce)
            )
            conversation = _add_updated_tool_schemas(conversation, tools)
            # As in deepseek-recipe, deferred tools load through tool search.
            listed = [_tool_schema(t) for t in tools or [] if not _is_deferred(t)]
            if tools and not listed:
                raise ValueError(
                    "At least one tool must have defer_loading=false; "
                    "all tools cannot be deferred."
                )
            if listed:
                system = next(
                    (
                        m
                        for m in conversation
                        if m["role"] == "system" and "updated_tools" not in m
                    ),
                    None,
                )
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = listed
            # Tool definitions and the response format schema are plain text.
            for message in conversation:
                for key in ("tools", "updated_tools", "response_format"):
                    if key in message:
                        message[key] = _escape_deep(message[key], escape)

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "
                    "or an integer within [1, 100] in chat_template_kwargs"
                )

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
                image_order=image_order,
                add_generation_prompt=kwargs.get("add_generation_prompt", True),
                continue_final_message=kwargs.get("continue_final_message", False),
            )
            sentinel_re = (
                re.compile(f"{_ESCAPE_OPEN}{nonce}:(.*?){_ESCAPE_CLOSE}", re.DOTALL)
                if nonce in prompt
                else None
            )
            if not kwargs.get("tokenize", True):
                # Tokenizing this text again would make the escaped tokens special.
                if sentinel_re is None:
                    return prompt
                return sentinel_re.sub(lambda m: m.group(1), prompt)

            # As in deepseek-recipe, the text between two special tokens is
            # encoded whole, so the texts that earlier turns encoded are reused.
            regions, special_ids = _split_special_tokens(
                prompt, sentinel_re, added_tokens_re, added_vocab
            )
            region_ids = cache.encode(regions, encode_plain)
            ids: list[int] = []
            for region, special_id in zip(region_ids, special_ids):
                ids += region
                ids.append(special_id)
            ids += region_ids[-1]
            max_length = kwargs.get("max_length")
            if kwargs.get("truncation") and max_length is not None:
                if getattr(self, "truncation_side", "right") == "left":
                    ids = ids[max(len(ids) - max_length, 0) :]
                else:
                    ids = ids[:max_length]
            return ids

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer, cache)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:  # type: ignore[override]
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
