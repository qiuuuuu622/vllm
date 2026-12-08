# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hand-off of the prefill stage's rendered prompt to the decode stage.

A prefill response that hands its KV to a decode stage carries the prompt it
rendered in its `kv_transfer_params`, as `rendered_prompt`: `token_ids` is the
base64 of the little-endian int32 token ids, and `features`, for a multimodal
prompt, holds each item's hash and placeholder range in the
`MultiModalFeatures` schema. A decode request that carries `rendered_prompt`
in its own `kv_transfer_params` skips templating, tokenization and media
processing, and keeps the ids in an int32 buffer, without a Python int per
token. Its multimodal items stay metadata-only: the decode stage receives the
prompt KV instead of encoding the media, and the hashes and ranges keep its
prefix-cache block hashes equal to a full render's.
"""

import binascii
from array import array
from collections.abc import Sequence
from typing import Any

import numpy as np
import pybase64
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
from vllm.v1.token_buffer import TokenBuffer

logger = init_logger(__name__)

RENDERED_PROMPT = "rendered_prompt"

_PARAM = f"kv_transfer_params.{RENDERED_PROMPT}"
_TOKEN_DTYPE = np.dtype("<i4")

_OFFLOAD_ONLY_CONNECTORS = frozenset(
    {
        "HiSparseConnector",
        "LMCacheMPConnector",
        "OffloadingConnector",
        "SimpleCPUOffloadConnector",
    }
)


def with_rendered_prompt(
    kv_transfer_params: dict[str, Any] | None, engine_input: EngineInput | None
) -> dict[str, Any] | None:
    """Add the rendered prompt to the KV transfer params a prefill returns."""
    if (
        kv_transfer_params is None
        or engine_input is None
        or engine_input["type"] not in ("token", "multimodal")
    ):
        return kv_transfer_params
    prompt: dict[str, Any] = {
        "token_ids": encode_token_ids(engine_input["prompt_token_ids"])
    }
    if (features := _prompt_features(engine_input)) is not None:
        prompt["features"] = features
    return {**kv_transfer_params, RENDERED_PROMPT: prompt}


def encode_token_ids(token_ids: Sequence[int]) -> str:
    """Base64 of the little-endian int32 token ids."""
    packed = np.frombuffer(array("i", token_ids), dtype=np.int32)
    return pybase64.b64encode(packed.astype(_TOKEN_DTYPE, copy=False)).decode()


def pop_reused_prompt(
    request: Any,
    renderer: BaseRenderer,
    messages: list[Any] | None = None,
    *,
    enable_prompt_token_ids: bool = False,
) -> EngineInput | None:
    """Pop the prefill's rendered prompt forwarded in `kv_transfer_params`.

    It always leaves `kv_transfer_params`, keeping it out of the engine's
    sampling metadata. Returns None when `messages` must be rendered instead:
    the caller wants the rendered prompt back, the server has no KV transfer
    connector for prompt reuse and `enable_prompt_token_ids` is not set, media
    in `messages` comes without `features`, or this server cannot serve the
    items without their media.

    Raises:
        VLLMValidationError: If the rendered prompt is malformed.

    """
    kv = getattr(request, "kv_transfer_params", None)
    prompt = kv.pop(RENDERED_PROMPT, None) if isinstance(kv, dict) else None
    if prompt is None:
        return None
    if getattr(request, "echo", False) or getattr(request, "return_prompt_text", False):
        logger.debug("Rendering messages: the request returns its prompt.")
        return None
    # Without a connector, accepting a forwarded prompt would skip chat
    # templating, truncate_prompt_tokens, and tokenization on any
    # client-supplied text. Render messages by default so aggregated routers
    # keep working; an explicit server opt-in preserves direct reuse for
    # trusted pre-rendered requests.
    if (
        not _has_prompt_token_id_reuse_connector(renderer)
        and not enable_prompt_token_ids
    ):
        logger.warning_once(
            "Ignoring kv_transfer_params['rendered_prompt']: "
            "the server has no KV transfer connector configured for prompt id "
            "reuse and --enable-prompt-token-ids is not set, so messages are "
            "rendered instead. Set --enable-prompt-token-ids to keep reusing "
            "prompts forwarded by a trusted caller."
        )
        return None
    if not isinstance(prompt, dict):
        raise VLLMValidationError(f"`{_PARAM}` must be an object.", parameter=_PARAM)
    cache_salt = getattr(request, "cache_salt", None)
    features = prompt.get("features")
    if features is None:
        if has_non_text_content(messages):
            logger.debug("Rendering messages: media without prompt features.")
            return None
        return tokens_input(_token_ids(prompt, renderer), cache_salt=cache_salt)

    if not _serves_metadata_only_items(renderer.model_config):
        logger.debug("Rendering messages: items need their media here.")
        return None
    token_ids = _token_ids(prompt, renderer)
    parsed = _features(features, len(token_ids))
    allowed = renderer.get_mm_processor().info.allowed_mm_limits
    if any(len(hashes) > allowed.get(m, 0) for m, hashes in parsed.mm_hashes.items()):
        logger.debug("Rendering messages: prompt features exceed the item limits.")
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


def _prompt_features(engine_input: EngineInput) -> dict[str, Any] | None:
    """Item hashes and placeholder ranges of a multimodal prompt."""
    features = extract_mm_features(engine_input, mm_payload="none")
    if features is None:
        return None
    for placeholders in features.mm_placeholders.values():
        for placeholder in placeholders:
            if placeholder.is_embed is not None and all(placeholder.is_embed):
                # `None` means every position, and keeps the payload small.
                placeholder.is_embed = None
    return features.model_dump(exclude_none=True)


def _has_prompt_token_id_reuse_connector(renderer: BaseRenderer) -> bool:
    config = renderer.config.kv_transfer_config
    if config is None or config.kv_connector is None:
        return False
    if config.kv_connector == "MultiConnector":
        return any(
            (name := child.get("kv_connector")) is not None
            and name not in _OFFLOAD_ONLY_CONNECTORS
            for child in config.kv_connector_extra_config.get("connectors", [])
        )
    return config.kv_connector not in _OFFLOAD_ONLY_CONNECTORS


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


def _token_ids(prompt: dict[str, Any], renderer: BaseRenderer) -> TokenBuffer:
    data = prompt.get("token_ids")
    try:
        raw = pybase64.b64decode(data, validate=True) if isinstance(data, str) else b""
    except binascii.Error:
        raw = b""
    if not raw or len(raw) % _TOKEN_DTYPE.itemsize:
        raise VLLMValidationError(
            f"`{_PARAM}['token_ids']` must be the base64 of a non-empty "
            "little-endian int32 array.",
            parameter=_PARAM,
        )
    token_ids = TokenBuffer(np.frombuffer(raw, dtype=_TOKEN_DTYPE).astype(np.int32))
    # The engine checks this too, but only after a streamed response starts.
    renderer.validate_token_ids(token_ids, parameter=_PARAM)
    return token_ids


def _features(features: object, num_tokens: int) -> MultiModalFeatures:
    try:
        parsed = MultiModalFeatures.model_validate(features)
    except ValidationError as e:
        raise VLLMValidationError(
            f"Invalid `{_PARAM}['features']`: {e}", parameter=_PARAM
        ) from e
    if any(
        p.offset + p.length > num_tokens
        for placeholders in parsed.mm_placeholders.values()
        for p in placeholders
    ):
        raise VLLMValidationError(
            f"`{_PARAM}['features']` has a placeholder beyond the {num_tokens} "
            "prompt tokens.",
            parameter=_PARAM,
        )
    return parsed
