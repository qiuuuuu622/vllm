# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for reasoning_effort -> enable_thinking mapping.

Models like Gemma4 require enable_thinking=True in chat_template_kwargs to
activate thinking mode. This mapping ensures that when a user requests
reasoning (via reasoning_effort or reasoning.effort), the template kwarg
is injected automatically.
"""

import pytest
from openai.types.shared import Reasoning
from pydantic import ValidationError

from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest


def _build_chat_request(**kwargs) -> ChatCompletionRequest:
    defaults = dict(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
    )
    defaults.update(kwargs)
    return ChatCompletionRequest(**defaults)


def _build_responses_request(**kwargs) -> ResponsesRequest:
    defaults = dict(
        model="test-model",
        input=[{"role": "user", "content": "Hello"}],
    )
    defaults.update(kwargs)
    return ResponsesRequest(**defaults)


class TestChatCompletionReasoningEffort:
    """Chat Completions: reasoning_effort -> enable_thinking."""

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_non_none_effort_injects_enable_thinking_true(self, effort):
        request = _build_chat_request(reasoning_effort=effort)
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is True

    def test_none_effort_injects_enable_thinking_false(self):
        request = _build_chat_request(reasoning_effort="none")
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False

    def test_no_effort_does_not_inject(self):
        request = _build_chat_request()
        params = request.build_chat_params(None, "auto")
        assert "enable_thinking" not in params.chat_template_kwargs

    def test_explicit_user_kwarg_not_overridden(self):
        request = _build_chat_request(
            reasoning_effort="high",
            chat_template_kwargs={"enable_thinking": False},
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False

    def test_reasoning_effort_still_in_kwargs(self):
        request = _build_chat_request(reasoning_effort="high")
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["reasoning_effort"] == "high"

    def test_effort_map_rewrites_listed_efforts_only(self):
        """Unsupported efforts are rewritten; the rest reach the template as-is."""
        effort_map = {"medium": "low"}

        mapped = _build_chat_request(reasoning_effort="medium")
        params = mapped.build_chat_params(None, "auto", effort_map)
        assert params.chat_template_kwargs["reasoning_effort"] == "low"

        unmapped = _build_chat_request(reasoning_effort="high")
        params = unmapped.build_chat_params(None, "auto", effort_map)
        assert params.chat_template_kwargs["reasoning_effort"] == "high"

    @pytest.mark.parametrize(
        ("effort", "effort_map", "enable_thinking"),
        [("minimal", {"minimal": "none"}, False), ("none", {"none": "low"}, True)],
    )
    def test_enable_thinking_follows_mapped_effort(
        self, effort, effort_map, enable_thinking
    ):
        request = _build_chat_request(reasoning_effort=effort)
        params = request.build_chat_params(None, "auto", effort_map)
        assert params.chat_template_kwargs["enable_thinking"] is enable_thinking

    def test_effort_map_leaves_chat_template_kwargs_alone(self):
        """An effort passed straight to the template bypasses the map."""
        request = _build_chat_request(
            chat_template_kwargs={"reasoning_effort": "medium"},
        )
        params = request.build_chat_params(None, "auto", {"medium": "low"})
        assert params.chat_template_kwargs["reasoning_effort"] == "medium"


class TestResponsesReasoningEffort:
    """Responses API: reasoning.effort -> enable_thinking."""

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_non_none_effort_injects_enable_thinking_true(self, effort):
        request = _build_responses_request(
            reasoning=Reasoning(effort=effort),
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is True

    def test_none_effort_injects_enable_thinking_false(self):
        request = _build_responses_request(
            reasoning=Reasoning(effort="none"),
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False

    def test_no_reasoning_does_not_inject(self):
        request = _build_responses_request()
        params = request.build_chat_params(None, "auto")
        assert "enable_thinking" not in params.chat_template_kwargs

    def test_explicit_user_kwarg_not_overridden(self):
        request = _build_responses_request(
            reasoning=Reasoning(effort="high"),
            chat_template_kwargs={"enable_thinking": False},
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False

    def test_reasoning_effort_still_in_kwargs(self):
        request = _build_responses_request(
            reasoning=Reasoning(effort="high"),
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["reasoning_effort"] == "high"

    def test_effort_map_rewrites_effort(self):
        request = _build_responses_request(
            reasoning=Reasoning(effort="medium"),
        )
        params = request.build_chat_params(None, "auto", {"medium": "low"})
        assert params.chat_template_kwargs["reasoning_effort"] == "low"


class TestChatCompletionThinkingConfig:
    """Chat Completions: top-level `thinking` -> `enable_thinking`/`clear_thinking`."""

    @pytest.mark.parametrize(
        ("thinking_type", "expected"),
        [("enabled", True), ("disabled", False)],
    )
    def test_thinking_type_maps_to_enable_thinking(self, thinking_type, expected):
        request = _build_chat_request(thinking={"type": thinking_type})
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is expected
        assert "clear_thinking" not in params.chat_template_kwargs

    def test_thinking_clear_thinking_propagated(self):
        request = _build_chat_request(
            thinking={"type": "enabled", "clear_thinking": True}
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is True
        assert params.chat_template_kwargs["clear_thinking"] is True

    def test_explicit_chat_template_kwargs_take_precedence(self):
        request = _build_chat_request(
            thinking={"type": "enabled", "clear_thinking": True},
            chat_template_kwargs={"enable_thinking": False, "clear_thinking": False},
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False
        assert params.chat_template_kwargs["clear_thinking"] is False

    def test_thinking_overrides_reasoning_effort_enable_thinking(self):
        request = _build_chat_request(
            reasoning_effort="high",
            thinking={"type": "disabled"},
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False
        assert params.chat_template_kwargs["reasoning_effort"] == "high"

    def test_invalid_thinking_type_rejected(self):
        with pytest.raises(ValidationError):
            _build_chat_request(thinking={"type": "auto"})

    def test_batch_chat_completion_forwards_thinking(self):
        batch = BatchChatCompletionRequest(
            model="test-model",
            messages=[[{"role": "user", "content": "Hello"}]],
            thinking={"type": "disabled", "clear_thinking": True},
        )
        single = batch.to_chat_completion_request(batch.messages[0])
        params = single.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["enable_thinking"] is False
        assert params.chat_template_kwargs["clear_thinking"] is True
