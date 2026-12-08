# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-side reuse of the prefill stage's rendered prompt."""

import io
import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pybase64 as base64
import pytest
import torch
from PIL import Image

from tests.models.utils import build_model_context
from vllm import SamplingParams
from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import MultiModalInput, TokensInput, mm_input, tokens_input
from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange
from vllm.renderers.deepseek_v4 import DeepseekV41Renderer
from vllm.renderers.params import ChatParams
from vllm.renderers.prompt_reuse import (
    encode_token_ids,
    pop_reused_prompt,
    with_rendered_prompt,
)
from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.token_buffer import TokenBuffer

pytestmark = pytest.mark.cpu_test


def _image_part(color: str, size: tuple[int, int]) -> dict:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


_MESSAGES = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is this?"},
            _image_part("red", (224, 224)),
        ],
    },
    {"role": "assistant", "content": "A red square."},
    {
        "role": "user",
        "content": [
            _image_part("blue", (336, 560)),
            {"type": "text", "text": "And this?"},
        ],
    },
]


@pytest.fixture(scope="module")
def decode_stage():
    """DeepSeek-V4.1's renderer and input processor on a KV consumer."""
    ctx = build_model_context(
        "deepseek-ai/DeepSeek-V4.1-Flash", limit_mm_per_prompt={"image": 2}
    )
    config = VllmConfig(
        model_config=ctx.model_config,
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_consumer"
        ),
    )
    renderer = DeepseekV41Renderer(
        config, get_deepseek_v41_tokenizer(ctx.get_tokenizer())
    )
    yield renderer, InputProcessor(config, renderer)
    renderer.shutdown()


def _forwarded(ids: list[int], features: object = None) -> SimpleNamespace:
    """A decode request carrying a prefill's rendered prompt."""
    prompt: dict = {"token_ids": encode_token_ids(ids)}
    if features is not None:
        prompt["features"] = json.loads(json.dumps(features))
    return SimpleNamespace(
        kv_transfer_params={"do_remote_prefill": True, "rendered_prompt": prompt}
    )


def _handoff(engine_input) -> dict:
    """The `rendered_prompt` a prefill returns for this engine input."""
    params = with_rendered_prompt({}, engine_input)
    assert params is not None
    return params["rendered_prompt"]


def _block_hashes(processor: InputProcessor, engine_input) -> list:
    """Prompt block hashes as the engine computes them after the IPC hop."""
    init_none_hash(sha256)
    request = processor.process_inputs(
        "req", engine_input, SamplingParams(max_tokens=1), ("generate",)
    )
    frames = MsgpackEncoder().encode(_with_packed_prompt(request))
    decoded = MsgpackDecoder(EngineCoreRequest).decode(frames)
    block_hasher = get_request_block_hasher(64, sha256)
    return Request.from_engine_core_request(decoded, block_hasher).block_hashes


def test_reused_multimodal_prompt_matches_full_render(decode_stage):
    """Reuse keeps a full render's items, so the prefix-cache keys match.

    Reusing the same ids as text would hash the image blocks without their
    items, letting another image of the same size hit them.
    """
    renderer, processor = decode_stage
    _, (full,) = renderer.render_chat(
        [_MESSAGES], ChatParams(chat_template_kwargs={"thinking": False})
    )
    ids = list(full["prompt_token_ids"])
    handoff = with_rendered_prompt({"do_remote_prefill": True}, full)
    request = SimpleNamespace(kv_transfer_params=json.loads(json.dumps(handoff)))

    reused = cast(MultiModalInput, pop_reused_prompt(request, renderer, _MESSAGES))

    assert request.kv_transfer_params == {"do_remote_prefill": True}
    assert reused["prompt_token_ids"] == ids
    assert reused["mm_hashes"] == full["mm_hashes"]
    assert [(p.offset, p.length) for p in reused["mm_placeholders"]["image"]] == [
        (p.offset, p.length) for p in full["mm_placeholders"]["image"]
    ]
    assert not any(reused["mm_kwargs"]["image"])
    full_hashes = _block_hashes(processor, full)
    assert _block_hashes(processor, reused) == full_hashes
    assert _block_hashes(processor, tokens_input(ids))[0] != full_hashes[0]


@pytest.mark.parametrize(
    "features",
    [
        {
            "mm_hashes": {"image": ["a", "b", "c"]},
            "mm_placeholders": {
                "image": [{"offset": i, "length": 1} for i in range(3)]
            },
        },
        {
            "mm_hashes": {"audio": ["a"]},
            "mm_placeholders": {"audio": [{"offset": 0, "length": 1}]},
        },
    ],
    ids=["over_limit", "unsupported_modality"],
)
def test_reuse_renders_messages_beyond_item_limits(decode_stage, features):
    """Items the model would not accept are left to the full render."""
    renderer, _ = decode_stage
    assert pop_reused_prompt(_forwarded([1, 2, 3, 4, 5], features), renderer) is None


def _renderer(
    *,
    kv_consumer: bool = True,
    mrope: bool = False,
    hybrid: bool = False,
    reprefillable: int = 0,
) -> MagicMock:
    renderer = MagicMock()
    renderer.model_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(allow_missing_mm_embeddings=kv_consumer),
        uses_mrope=mrope,
        is_hybrid=hybrid,
    )
    renderer.config = SimpleNamespace(
        num_reprefillable_tokens=reprefillable,
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_consumer"
        ),
    )
    renderer.get_mm_processor.return_value.info.allowed_mm_limits = {"image": 2}
    return renderer


_FEATURES = {
    "mm_hashes": {"image": ["a"]},
    "mm_placeholders": {"image": [{"offset": 1, "length": 2}]},
}


def test_prompt_features_round_trip_embed_masks():
    """All-embed masks travel as null, others as they are."""
    mask = torch.tensor([False, True, True])
    full = mm_input(
        prompt_token_ids=[7, 7, 7, 7, 7, 1],
        mm_kwargs=MultiModalKwargsItems({"image": [None, None]}),
        mm_hashes={"image": ["a", "b"]},
        mm_placeholders={
            "image": [
                PlaceholderRange(0, 2, is_embed=torch.tensor([True, True])),
                PlaceholderRange(2, 3, is_embed=mask),
            ]
        },
    )
    features = _handoff(full)["features"]
    assert features == {
        "mm_hashes": {"image": ["a", "b"]},
        "mm_placeholders": {
            "image": [
                {"offset": 0, "length": 2},
                {"offset": 2, "length": 3, "is_embed": [False, True, True]},
            ]
        },
    }
    assert "features" not in _handoff(tokens_input([1]))

    reused = cast(
        MultiModalInput,
        pop_reused_prompt(_forwarded([7, 7, 7, 7, 7, 1], features), _renderer()),
    )
    first, second = reused["mm_placeholders"]["image"]
    assert first == PlaceholderRange(0, 2)
    assert torch.equal(second.is_embed, mask)
    assert reused["skip_mm_cache"]


@pytest.mark.parametrize(
    ("renderer", "ids"),
    [
        (_renderer(kv_consumer=False), [5, 9, 9, 6]),
        (_renderer(mrope=True), [5, 9, 9, 6]),
        (_renderer(hybrid=True), [5, 9, 9, 6]),
        (_renderer(), [5, 9, 9]),
        (_renderer(reprefillable=2), [5, 9, 9, 6]),
    ],
    ids=[
        "not_kv_consumer",
        "mrope",
        "hybrid",
        "last_token_is_placeholder",
        "drafter_lookahead_holds_placeholder",
    ],
)
def test_reuse_renders_messages_when_items_need_media(renderer, ids):
    """Fall back to rendering when the decode stage might encode an item."""
    request = _forwarded(ids, _FEATURES)
    assert pop_reused_prompt(request, renderer) is None
    assert request.kv_transfer_params == {"do_remote_prefill": True}


@pytest.mark.parametrize(
    "features",
    [
        [],
        {"mm_hashes": {"image": ["a"]}},
        {
            "mm_hashes": {"image": ["a"]},
            "mm_placeholders": {"image": [{"offset": 3, "length": 2}]},
        },
    ],
    ids=["not_a_dict", "missing_placeholders", "beyond_prompt"],
)
def test_reuse_rejects_invalid_prompt_features(features):
    with pytest.raises(VLLMValidationError, match="features"):
        pop_reused_prompt(_forwarded([5, 9, 9, 6], features), _renderer())


def test_rendered_prompt_round_trips_as_int32_buffer(decode_stage):
    """The decode stage reads the ids into an int32 buffer, which the engine
    hashes like the list a full render produces."""
    renderer, processor = decode_stage
    ids = [0, 1, 128000, *range(300, 428)]
    request = _forwarded(ids)

    reused = cast(TokensInput, pop_reused_prompt(request, renderer))

    assert isinstance(reused["prompt_token_ids"], TokenBuffer)
    assert reused["prompt_token_ids"] == ids
    assert request.kv_transfer_params == {"do_remote_prefill": True}
    assert _block_hashes(processor, reused) == _block_hashes(
        processor, tokens_input(ids)
    )
    assert with_rendered_prompt(None, tokens_input(ids)) is None
