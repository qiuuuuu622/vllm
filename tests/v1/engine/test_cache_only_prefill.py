# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Invalid cache-only requests must fail before EngineCore's ADD dispatcher."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.cache_only import validate_dsv41_cache_only_request
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.input_processor import InputProcessor

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _request(
    request_id: str,
    kv_transfer_params: dict | None,
    *,
    prompt_logprobs: int | None = None,
    mm_features: list[MultiModalFeatureSpec] | None = None,
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=mm_features,
        sampling_params=SamplingParams(
            max_tokens=1,
            prompt_logprobs=prompt_logprobs,
            extra_args={"kv_transfer_params": kv_transfer_params},
        ),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


@pytest.mark.parametrize(
    ("kv_transfer_params", "prompt_logprobs", "message"),
    [
        (None, None, "cache-only remote decode request"),
        (
            {"do_remote_decode": True, "cache_only": False},
            None,
            "cache-only remote decode",
        ),
        (
            {
                "do_remote_decode": True,
                "do_remote_prefill": True,
                "cache_only": True,
            },
            None,
            "cache-only remote decode request",
        ),
        (
            {
                "do_remote_decode": True,
                "cache_only": True,
            },
            1,
            "does not support prompt logprobs",
        ),
    ],
)
def test_cache_only_request_validation_is_request_scoped(
    kv_transfer_params, prompt_logprobs, message
):
    core = SimpleNamespace(
        vllm_config=SimpleNamespace(
            is_dsv41_encoder_only_prefill=True,
            lora_config=None,
            watermark_config=None,
            aux_output_config=SimpleNamespace(object_key_prefix=None),
        ),
        mm_receiver_cache=None,
        request_block_hasher=None,
        prefix_hash_config=None,
        prompt_hash_cache=None,
        structured_output_manager=MagicMock(),
        scheduler=MagicMock(),
        get_supported_tasks=lambda: ("generate",),
    )
    bad_request = _request("bad", kv_transfer_params, prompt_logprobs=prompt_logprobs)

    with pytest.raises(VLLMValidationError, match=message):
        EngineCore.preprocess_add_request(core, bad_request)

    # Accepts both explicit cache_only=True (upstream proxy) and omitted
    # cache_only (dynamo-vllm-sidecar sending {"do_remote_decode": True}).
    for req_id, params in (
        ("good-explicit", {"do_remote_decode": True, "cache_only": True}),
        ("good-sidecar", {"do_remote_decode": True}),
    ):
        good_request = _request(req_id, params)
        request, wave = EngineCore.preprocess_add_request(core, good_request)
        EngineCore.add_request(core, request, wave)
        assert core.scheduler.add_request.call_args.args[0] is request


def test_cache_only_request_accepts_multimodal_and_validates_other_guards():
    for kv_transfer_params in (
        {"do_remote_decode": True, "cache_only": True},
        {"do_remote_decode": True},
    ):
        params = SamplingParams(
            max_tokens=1,
            extra_args={"kv_transfer_params": kv_transfer_params},
        )
        validate_dsv41_cache_only_request(params, None, has_mm_features=True)

    # Other guards still apply when mm_features are present.
    with pytest.raises(VLLMValidationError, match="generative requests only"):
        validate_dsv41_cache_only_request(
            SamplingParams(
                max_tokens=1,
                extra_args={"kv_transfer_params": {"do_remote_decode": True}},
            ),
            object(),  # type: ignore[arg-type]
            has_mm_features=True,
        )
    with pytest.raises(VLLMValidationError, match="cache-only remote decode"):
        validate_dsv41_cache_only_request(
            SamplingParams(
                max_tokens=1,
                extra_args={
                    "kv_transfer_params": {
                        "do_remote_decode": True,
                        "cache_only": False,
                    }
                },
            ),
            None,
            has_mm_features=True,
        )
    with pytest.raises(VLLMValidationError, match="prompt logprobs"):
        validate_dsv41_cache_only_request(
            SamplingParams(
                max_tokens=1,
                prompt_logprobs=1,
                extra_args={
                    "kv_transfer_params": {
                        "do_remote_decode": True,
                        "cache_only": True,
                    }
                },
            ),
            None,
            has_mm_features=True,
        )

    # EngineCore.preprocess_add_request accepts multimodal cache-only requests.
    core = SimpleNamespace(
        vllm_config=SimpleNamespace(
            is_dsv41_encoder_only_prefill=True,
            lora_config=None,
            watermark_config=None,
            aux_output_config=SimpleNamespace(object_key_prefix=None),
        ),
        mm_receiver_cache=None,
        request_block_hasher=None,
        prefix_hash_config=None,
        prompt_hash_cache=None,
        structured_output_manager=MagicMock(),
        scheduler=MagicMock(),
        get_supported_tasks=lambda: ("generate",),
    )
    mm_feat = MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier="img-cache-only-0",
        mm_position=PlaceholderRange(offset=0, length=2),
    )
    mm_request = _request(
        "good-mm",
        {"do_remote_decode": True},
        mm_features=[mm_feat],
    )
    request, wave = EngineCore.preprocess_add_request(core, mm_request)
    EngineCore.add_request(core, request, wave)
    assert core.scheduler.add_request.call_args.args[0] is request
    assert request.has_encoder_inputs


def test_frontend_rejects_bad_p_request_before_engine_admission():
    processor = InputProcessor.__new__(InputProcessor)
    processor.vllm_config = SimpleNamespace(
        is_dsv41_encoder_only_prefill=True,
        watermark_config=None,
        aux_output_config=SimpleNamespace(object_key_prefix=None),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_size_local=1,
            local_engines_only=False,
        ),
    )
    processor.model_config = SimpleNamespace(max_model_len=128)
    processor.renderer = SimpleNamespace(tokenizer=None, get_eos_token_id=lambda: 2)
    processor.generation_config_fields = {}
    processor._validate_params = MagicMock()  # type: ignore[method-assign]
    processor._validate_lora = MagicMock()  # type: ignore[method-assign]
    processor._validate_model_inputs = MagicMock()  # type: ignore[method-assign]
    prompt = {"type": "tokens", "prompt_token_ids": [1, 2, 3]}

    with pytest.raises(VLLMValidationError, match="cache-only remote decode"):
        processor.process_inputs(
            "bad", prompt, SamplingParams(max_tokens=1), ("generate",)
        )

    good_params = SamplingParams(
        max_tokens=1,
        extra_args={
            "kv_transfer_params": {
                "do_remote_decode": True,
                "cache_only": True,
            }
        },
    )
    good_request = processor.process_inputs("good", prompt, good_params, ("generate",))
    assert good_request.request_id == "good"
