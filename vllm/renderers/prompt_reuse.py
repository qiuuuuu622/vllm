# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse of the prefill stage's rendered prompt on the decode stage.

A prefill response requested with `return_token_ids` carries the prompt's
token ids and, for a multimodal prompt, `kv_transfer_params["prompt_features"]`:
each item's hash and placeholder range in the `MultiModalFeatures` schema. A
decode request that carries both in its `kv_transfer_params` skips templating,
tokenization and media processing. Its multimodal items stay metadata-only:
the decode stage receives the prompt KV instead of encoding the media, and the
hashes and ranges keep its prefix-cache block hashes equal to a full render's.
"""

from typing import Annotated, Any

import msgspec
from pydantic import ValidationError

from vllm.config import ModelConfig
from vllm.entrypoints.scale_out.token_in_token_out.mm_features import (
    extract_mm_features,
    rebuild_mm_placeholders,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import MultiModalFeatures
from vllm.exceptions import VLLMValidationError
from vllm.inputs import EngineInput, mm_input, tokens_input
from vllm.logger import init_logger
from vllm.multimodal.inputs import MultiModalKwargsItem, MultiModalKwargsItems
from vllm.renderers.base import BaseRenderer
from vllm.renderers.chat_utils import has_non_text_content

logger = init_logger(__name__)

PROMPT_TOKEN_IDS = "prompt_token_ids"
PROMPT_FEATURES = "prompt_features"

_TOKEN_IDS_PARAM = f"kv_transfer_params.{PROMPT_TOKEN_IDS}"
_FEATURES_PARAM = f"kv_transfer_params.{PROMPT_FEATURES}"
# Rejects bools, unlike an isinstance check: bool is an int subclass.
_NON_NEGATIVE_INTS = list[Annotated[int, msgspec.Meta(ge=0)]]


def get_prompt_features(engine_input: EngineInput) -> dict[str, Any] | None:
    """The `prompt_features` of a rendered prompt, or None if it is text-only."""
    features = extract_mm_features(engine_input, mm_payload="none")
    if features is None:
        return None
    for placeholders in features.mm_placeholders.values():
        for placeholder in placeholders:
            if placeholder.is_embed is not None and all(placeholder.is_embed):
                # `None` means every position, and keeps the payload small.
                placeholder.is_embed = None
    return features.model_dump(exclude_none=True)


def with_prompt_features(
    kv_transfer_params: dict[str, Any] | None, features: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Add a prefill's `prompt_features` to the KV transfer params it returns."""
    if kv_transfer_params is None or features is None:
        return kv_transfer_params
    return {**kv_transfer_params, PROMPT_FEATURES: features}


def pop_reused_prompt(
    request: Any, renderer: BaseRenderer, messages: list[Any] | None = None
) -> EngineInput | None:
    """Pop the prefill's rendered prompt forwarded in `kv_transfer_params`.

    Both keys always leave `kv_transfer_params`, keeping them out of the
    engine's sampling metadata. Returns None when `messages` must be rendered
    instead: the caller wants the rendered prompt back, media in `messages`
    comes without `prompt_features`, or this server cannot serve the items
    without their media.

    Raises:
        VLLMValidationError: If the token ids or features are malformed.

    """
    kv = getattr(request, "kv_transfer_params", None)
    if not isinstance(kv, dict):
        return None
    ids = kv.pop(PROMPT_TOKEN_IDS, None)
    features = kv.pop(PROMPT_FEATURES, None)
    if ids is None:
        return None
    if getattr(request, "echo", False) or getattr(request, "return_prompt_text", False):
        logger.debug("Rendering messages: the request returns its prompt.")
        return None
    cache_salt = getattr(request, "cache_salt", None)
    if features is None:
        if has_non_text_content(messages):
            logger.debug("Rendering messages: media without prompt_features.")
            return None
        return tokens_input(_token_ids(ids, renderer), cache_salt=cache_salt)

    if not _serves_metadata_only_items(renderer.model_config):
        logger.debug("Rendering messages: items need their media here.")
        return None
    token_ids = _token_ids(ids, renderer)
    parsed = _features(features, len(token_ids))
    allowed = renderer.get_mm_processor().info.allowed_mm_limits
    if any(len(hashes) > allowed.get(m, 0) for m, hashes in parsed.mm_hashes.items()):
        logger.debug("Rendering messages: prompt_features exceed the item limits.")
        return None
    # The prefill stage leaves the prompt's tail to the decode stage: the last
    # token, or the drafter's lookahead that is not final yet.
    tail_start = len(token_ids) - max(1, renderer.config.num_reprefillable_tokens)
    if any(
        p.offset + p.length > tail_start
        for placeholders in parsed.mm_placeholders.values()
        for p in placeholders
    ):
        logger.debug("Rendering messages: the decode stage computes an item.")
        return None
    engine_input = mm_input(
        prompt_token_ids=token_ids,
        mm_kwargs=MultiModalKwargsItems(
            {
                modality: [MultiModalKwargsItem() for _ in hashes]
                for modality, hashes in parsed.mm_hashes.items()
            }
        ),
        mm_hashes=parsed.mm_hashes,
        mm_placeholders=rebuild_mm_placeholders(parsed.mm_placeholders),
        cache_salt=cache_salt,
    )
    engine_input["skip_mm_cache"] = True
    return engine_input


def _serves_metadata_only_items(model_config: ModelConfig) -> bool:
    """Whether items without media are safe here.

    On a KV or EC consumer the scheduler fails a request rather than encode
    such an item, e.g. to recompute a failed KV load. M-RoPE positions need
    each item's grid, which the features omit. A hybrid model's decode stage
    recomputes the prompt back to a state checkpoint, which may hold items.
    """
    mm_config = model_config.multimodal_config
    return (
        mm_config is not None
        and mm_config.allow_missing_mm_embeddings
        and not model_config.uses_mrope
        and not model_config.is_hybrid
    )


def _token_ids(ids: object, renderer: BaseRenderer) -> list[int]:
    try:
        token_ids = msgspec.convert(ids, _NON_NEGATIVE_INTS)
    except msgspec.ValidationError:
        token_ids = None
    if not isinstance(ids, list) or not token_ids:
        raise VLLMValidationError(
            f"`kv_transfer_params['{PROMPT_TOKEN_IDS}']` must be a non-empty list "
            "of non-negative integers.",
            parameter=_TOKEN_IDS_PARAM,
        )
    # The engine checks this too, but only after a streamed response starts.
    renderer.validate_token_ids(token_ids, parameter=_TOKEN_IDS_PARAM)
    return token_ids


def _features(features: object, num_tokens: int) -> MultiModalFeatures:
    try:
        parsed = MultiModalFeatures.model_validate(features)
    except ValidationError as e:
        raise VLLMValidationError(
            f"Invalid `kv_transfer_params['{PROMPT_FEATURES}']`: {e}",
            parameter=_FEATURES_PARAM,
        ) from e
    if any(
        p.offset + p.length > num_tokens
        for placeholders in parsed.mm_placeholders.values()
        for p in placeholders
    ):
        raise VLLMValidationError(
            f"`kv_transfer_params['{PROMPT_FEATURES}']` has a placeholder beyond "
            f"the {num_tokens} prompt tokens.",
            parameter=_FEATURES_PARAM,
        )
    return parsed
