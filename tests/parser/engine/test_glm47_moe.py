# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reasoning-boundary tests for the GLM-4.7 parser.

GLM can transition straight from reasoning into a tool call without ever
emitting `</think>`, so `<tool_call>` is an implicit reasoning
terminator. These cover that path plus the multi-turn prompts where an
earlier turn's markers must not be read as the current turn's state. The
streaming tests check that long tool arguments stream the same JSON as a
non-streaming parse, without converting the whole argument on every delta.
"""

import dataclasses
import json

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionToolsParam,
)
from vllm.parser import glm47_moe
from vllm.parser.glm47_moe import (
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
    Glm47MoeParser,
    _glm47_arg_value_extender,
    glm47_moe_config,
)

THINK_S, THINK_E = 1000, 1001
TOOL_S, TOOL_E = 1002, 1003
ASSISTANT, OBSERVATION, USER = 1004, 1005, 1006
TEXT = 42  # stand-in for an ordinary reasoning/content token

VOCAB = {
    THINK_START: THINK_S,
    THINK_END: THINK_E,
    TOOL_CALL_START: TOOL_S,
    TOOL_CALL_END: TOOL_E,
    "<|assistant|>": ASSISTANT,
    "<|observation|>": OBSERVATION,
    "<|user|>": USER,
}


@pytest.fixture
def parser():
    return Glm47MoeParser(make_mock_tokenizer(VOCAB))


@pytest.fixture
def no_thinking_parser():
    return Glm47MoeParser(
        make_mock_tokenizer(VOCAB),
        chat_template_kwargs={"thinking": False},
    )


class TestIsReasoningEnd:
    def test_open_reasoning(self, parser):
        assert not parser.is_reasoning_end([THINK_S, TEXT])

    def test_think_end(self, parser):
        assert parser.is_reasoning_end([THINK_S, TEXT, THINK_E, TEXT])

    def test_tool_call_without_think_end(self, parser):
        """Reasoning -> tool call with no `</think>` still ends reasoning."""
        assert parser.is_reasoning_end([THINK_S, TEXT, TOOL_S, TEXT])

    def test_previous_turn_tool_call_ignored(self, parser):
        """A finished tool call from an earlier turn says nothing about the
        turn currently being generated."""
        prompt = [THINK_S, TEXT, TOOL_S, TEXT, TOOL_E, OBSERVATION, TEXT, ASSISTANT]
        assert not parser.is_reasoning_end(prompt)

    def test_previous_turn_think_end_ignored(self, parser):
        prompt = [THINK_S, TEXT, THINK_E, TEXT, USER, TEXT, ASSISTANT]
        assert not parser.is_reasoning_end(prompt)

    def test_empty_input(self, parser):
        assert not parser.is_reasoning_end([])

    def test_thinking_disabled(self, no_thinking_parser):
        assert no_thinking_parser.is_reasoning_end([THINK_S, TEXT])


class TestExtractContentIds:
    def test_think_end_wins_over_later_tool_call(self, parser):
        """Content between `</think>` and a tool call must survive."""
        ids = [THINK_S, TEXT, THINK_E, 20, 21, TOOL_S, 30, TOOL_E]
        assert parser.extract_content_ids(ids) == [20, 21, TOOL_S, 30, TOOL_E]

    def test_every_tool_call_after_think_end_kept(self, parser):
        ids = [THINK_E, 20, TOOL_S, 30, TOOL_E, 21, TOOL_S, 31, TOOL_E]
        assert parser.extract_content_ids(ids) == ids[1:]

    def test_falls_back_to_tool_call(self, parser):
        """Without `</think>`, content starts at the opener itself so the
        tool parser still receives a well-formed call."""
        ids = [THINK_S, TEXT, TOOL_S, 30, TOOL_E]
        assert parser.extract_content_ids(ids) == [TOOL_S, 30, TOOL_E]

    def test_falls_back_to_first_tool_call_of_turn(self, parser):
        ids = [THINK_S, TEXT, TOOL_S, 30, TOOL_E, TOOL_S, 31, TOOL_E]
        assert parser.extract_content_ids(ids) == ids[2:]

    def test_previous_turn_tool_call_ignored(self, parser):
        ids = [TOOL_S, 30, TOOL_E, OBSERVATION, TEXT, ASSISTANT, THINK_S, TEXT]
        assert parser.extract_content_ids(ids) == ids

    def test_no_markers_returns_input_ids(self, parser):
        assert parser.extract_content_ids([20, 21]) == [20, 21]

    def test_thinking_disabled(self, no_thinking_parser):
        ids = [THINK_S, TEXT, TOOL_S]
        assert no_thinking_parser.extract_content_ids(ids) == ids


WRITE_TOOL = ChatCompletionToolsParam(
    type="function",
    function={
        "name": "Write",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "line_count": {"type": "integer"},
                "content": {"type": "string"},
            },
        },
    },
)
CALL_HEAD = (
    f"{THINK_END}{TOOL_CALL_START}Write\n"
    "<arg_key>file_path</arg_key><arg_value>/repo/app.py</arg_value>\n"
    "<arg_key>line_count</arg_key><arg_value>120</arg_value>\n"
    "<arg_key>content</arg_key><arg_value>"
)
CALL_TAIL = f"</arg_value>\n{TOOL_CALL_END}"
# Escapes, non-ASCII, and tag-like text that must stay inside the value.
CONTENT_LINE = 'if a < b > c: print("x\\y")  # </div> </arg_ <arg_key>\t\u00e9\n'
# A model stuck in a loop repeats closed argument pairs inside one call.
LOOP_HEAD = (
    f"{THINK_END}{TOOL_CALL_START}Write\n"
    "<arg_key>file_path</arg_key><arg_value>/repo/app.py</arg_value>\n"
)
LOOP_PAIRS = (
    "<arg_key>content</arg_key><arg_value>a > b</arg_value>\n"
    "<arg_key>line_count</arg_key><arg_value>1</arg_value>\n"
)
MANY_PAIRS = "".join(
    f"<arg_key>k{i}</arg_key><arg_value>a > b</arg_value>\n" for i in range(400)
)


def _pieces(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _stream_arguments(parser, request, chunks: list[str]) -> str:
    args = []
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(chunk, [], request, finished=i == len(chunks) - 1)
        for tool_call in (delta and delta.tool_calls) or []:
            if tool_call.function and tool_call.function.arguments:
                args.append(tool_call.function.arguments)
    return "".join(args)


TODO_TOOL = ChatCompletionToolsParam(
    type="function",
    function={
        "name": "TodoWrite",
        "parameters": {
            "type": "object",
            "properties": {
                "todos": {"type": "array", "items": {"type": "object"}},
                "meta": {"type": ["object", "null"]},
                "note": {"type": "string"},
            },
        },
    },
)
# Raw JSON as a model writes it: indentation, escapes, a surrogate pair,
# tag-like text and numbers whose serialisation json.dumps normalises.
TODOS = (
    '[\n  {"content": "a\\"b <x> </div>", "status": "pending", "n": 1.50},\n'
    '  {"content": "\\u00e9\\ud83d\\ude00", "status": "done",'
    ' "v": [1e2, -0, true, null]}\n]'
)
NOTE = "<arg_key>note</arg_key><arg_value>x</arg_value>\n"


def _todo_call(*args: tuple[str, str]) -> str:
    pairs = "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>\n" for k, v in args
    )
    return f"{THINK_END}{TOOL_CALL_START}TodoWrite\n{pairs}{TOOL_CALL_END}"


def _stream_until(parser, request, chunks: list[str], marker: str) -> tuple[str, str]:
    """All streamed arguments, and those streamed once the text holds
    `marker`."""
    args, at_marker, text = [], None, ""
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(chunk, [], request, finished=i == len(chunks) - 1)
        for tool_call in (delta and delta.tool_calls) or []:
            if tool_call.function and tool_call.function.arguments:
                args.append(tool_call.function.arguments)
        text += chunk
        if at_marker is None and marker in text:
            at_marker = "".join(args)
    return "".join(args), at_marker or ""


class TestStreamedJsonArguments:
    @pytest.mark.parametrize("size", [1, 3, 7])
    @pytest.mark.parametrize(
        "tail", [[], [("note", "x")], [("meta", '{"k": [ ]}'), ("note", "x")]]
    )
    def test_array_streams_while_open(self, mock_request, size, tail):
        mock_request.tools = [TODO_TOOL]
        text = _todo_call(("todos", TODOS), *tail)

        streamed, open_args = _stream_until(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, size),
            '"status": "done"',
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert streamed == result.tool_calls[0].function.arguments
        # The first element is out before the array closes.
        assert open_args.startswith('{"todos": [{"content": "a\\"b <x> </div>"')
        assert '"n": 1.5}, {"content": "\u00e9\U0001f600"' in open_args

    def test_object_key_streams_before_it_closes(self, mock_request):
        mock_request.tools = [TODO_TOOL]
        key = "completed] a key the model never closed " * 4
        text = _todo_call(("todos", f'[{{"{key}": 1}}]'))

        streamed, open_args = _stream_until(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 3),
            "never closed",
        )

        assert json.loads(streamed) == {"todos": [{key: 1}]}
        assert '{"todos": [{"completed] a key the model never closed' in open_args

    def test_repeated_key_completes_from_raw_text(self, mock_request):
        mock_request.tools = [TODO_TOOL]
        text = _todo_call(("todos", '[{"a": 1, "a": 2}]'), ("note", "x"))

        streamed, _ = _stream_until(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 2),
            "\0",
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert streamed == '{"todos": [{"a": 1, "a": 2}], "note": "x"}'
        assert json.loads(streamed) == json.loads(
            result.tool_calls[0].function.arguments
        )

    @pytest.mark.parametrize(
        ("value", "expected"),
        [("[1, 2", '{"todos": [1, 2}'), ("[1, 2} tail", '{"todos": [1, 2} tail}')],
    )
    def test_invalid_json_completes_from_raw_text(self, mock_request, value, expected):
        """Raw text past the point the value stops being JSON streams as it
        arrives."""
        mock_request.tools = [TODO_TOOL]
        text = _todo_call(("todos", value))

        streamed, open_args = _stream_until(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 3),
            "tail",
        )

        assert streamed == expected
        assert "tail" not in value or open_args.endswith("2} tail")

    def test_string_value_of_array_key_is_held(self, mock_request):
        mock_request.tools = [TODO_TOOL]
        text = _todo_call(("todos", '"[1]"'))

        streamed, open_args = _stream_until(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 1),
            '"[1]',
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert open_args == '{"todos": '
        assert streamed == result.tool_calls[0].function.arguments


def _stream_text(parser, request, chunks: list[str], marker: str):
    """Streamed content and arguments, and the content streamed once the
    text holds `marker`."""
    content, args, at_marker, text = [], [], None, ""
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(chunk, [], request, finished=i == len(chunks) - 1)
        if delta and delta.content:
            content.append(delta.content)
        for tool_call in (delta and delta.tool_calls) or []:
            if tool_call.function and tool_call.function.arguments:
                args.append(tool_call.function.arguments)
        text += chunk
        if at_marker is None and marker in text:
            at_marker = "".join(content)
    return "".join(content), "".join(args), at_marker or ""


WRITE_CALL = (
    f"{TOOL_CALL_START}Write\n"
    "<arg_key>file_path</arg_key><arg_value>/b</arg_value>\n"
    f"{TOOL_CALL_END}"
)


class TestRejectedToolCalls:
    """A call naming no request tool streams back as content as soon as its
    name segment cannot become a tool name, so a long malformed call holds
    nothing back and the calls after it keep streaming."""

    @pytest.mark.parametrize(
        "body",
        [
            'Write\n{"file_path": "/a", "content": "long body"}',
            "Wrote\n<arg_key>file_path</arg_key><arg_value>/a long body</arg_value>\n",
            "Write ls -la /a && echo long body\n",
        ],
    )
    def test_streams_as_content(self, mock_request, body):
        mock_request.tools = [WRITE_TOOL]
        rejected = f"{TOOL_CALL_START}{body}{TOOL_CALL_END}"
        text = f"{THINK_END}{rejected}{WRITE_CALL}"

        content, args, open_content = _stream_text(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 2),
            "long body",
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert content == result.content == rejected
        assert open_content.startswith(rejected[: rejected.index("/a")])
        assert [tc.function.name for tc in result.tool_calls] == ["Write"]
        assert (
            args == result.tool_calls[0].function.arguments == ('{"file_path": "/b"}')
        )

    def test_name_prefix_rejected_when_segment_closes(self, mock_request):
        mock_request.tools = [WRITE_TOOL]
        rejected = f"{TOOL_CALL_START}Wri\n<arg_key>a</arg_key>{TOOL_CALL_END}"
        text = f"{THINK_END}{rejected}"

        content, args, _ = _stream_text(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 3),
            "\0",
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert content == result.content == rejected
        assert args == ""
        assert not result.tools_called


BASH_TOOL = ChatCompletionToolsParam(
    type="function",
    function={
        "name": "Bash",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer"},
            },
        },
    },
)
BASH_PAIR = "<arg_key>command</arg_key><arg_value>ls -la</arg_value>"


def _bash_call(body: str) -> str:
    return f"{THINK_END}{TOOL_CALL_START}Bash\n{BASH_PAIR}{body}{TOOL_CALL_END}"


class TestCallGrammar:
    """An accepted call ends where its arguments leave the arg_key/arg_value
    grammar. The rest of the block streams as content while it arrives, so
    junk inside a call (as models emit after an ignored end of turn) holds
    nothing back."""

    @pytest.mark.parametrize(
        "junk",
        [
            "\nI will run it now, long junk",
            "<arg_key>timeout</arg_key>long junk",
            "<arg_key>command</arg_key><arg_value>rm -rf / long junk</arg_value>",
            "<arg_key>" + "long junk " * 30,
            '<arg_key>background_id="long junk"</arg_value>',
        ],
        ids=[
            "between-pairs",
            "key-without-value",
            "repeated-key",
            "unclosed-key",
            "not-a-key",
        ],
    )
    def test_rest_of_call_streams_as_content(self, mock_request, junk):
        mock_request.tools = [BASH_TOOL]
        text = _bash_call(junk)

        content, args, open_content = _stream_text(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 2),
            "long junk",
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert args == result.tool_calls[0].function.arguments
        assert args == '{"command": "ls -la"}'
        assert content.strip() == result.content == (junk + TOOL_CALL_END).strip()
        assert open_content.strip().startswith(junk.strip()[:9])

    def test_scalar_with_text_streams_as_string(self, mock_request):
        mock_request.tools = [BASH_TOOL]
        text = _bash_call(
            "<arg_key>timeout</arg_key><arg_value>30 s, long text</arg_value>"
        )

        streamed, open_args = _stream_until(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 2),
            "long text",
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert streamed == result.tool_calls[0].function.arguments
        assert streamed == '{"command": "ls -la", "timeout": "30 s, long text"}'
        assert '"timeout": "30 s, long' in open_args

    @pytest.mark.parametrize(
        ("value", "expected"), [("30", 30), (" 1_000\n", 1000), ("-", "-")]
    )
    def test_scalar_that_may_coerce_is_held(self, mock_request, value, expected):
        mock_request.tools = [BASH_TOOL]
        text = _bash_call(f"<arg_key>timeout</arg_key><arg_value>{value}</arg_value>")

        streamed, _ = _stream_until(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 1),
            "\0",
        )

        assert json.loads(streamed) == {"command": "ls -la", "timeout": expected}

    def test_key_outside_schema_streams_as_text(self, mock_request):
        mock_request.tools = [BASH_TOOL]
        text = _bash_call("<arg_key>note</arg_key><arg_value>a long note</arg_value>")

        streamed, open_args = _stream_until(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, 2),
            "long",
        )

        assert streamed == '{"command": "ls -la", "note": "a long note"}'
        assert '"note": "a lo' in open_args


class TestStreamedToolArguments:
    @pytest.mark.parametrize(
        "tools, line_count",
        [([], '"120"'), ([WRITE_TOOL], "120")],
        ids=["no_schema", "schema"],
    )
    def test_long_call_streams_non_streaming_arguments(
        self, mock_request, tools, line_count
    ):
        mock_request.tools = tools
        text = CALL_HEAD + CONTENT_LINE * 400 + CALL_TAIL

        streamed = _stream_arguments(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)), mock_request, _pieces(text, 7)
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert streamed == result.tool_calls[0].function.arguments
        assert f'"line_count": {line_count},' in streamed

    def test_conversions_do_not_grow_with_argument_length(self, mock_request):
        """The open value streams without re-running the converter."""
        mock_request.tools = [WRITE_TOOL]

        def streaming_conversions(lines: int) -> int:
            calls = 0
            base = glm47_moe_config()
            base_converter = base.arg_converter
            assert base_converter is not None

            def counting_converter(raw_args: str, partial: bool) -> str:
                nonlocal calls
                if partial:
                    calls += 1
                return base_converter(raw_args, partial)

            parser = Glm47MoeParser(
                make_mock_tokenizer(VOCAB),
                parser_engine_config=dataclasses.replace(
                    base, arg_converter=counting_converter
                ),
            )
            chunks = [
                *_pieces(CALL_HEAD, 4),
                *_pieces(CONTENT_LINE * lines, 4),
                *_pieces(CALL_TAIL, 4),
            ]
            _stream_arguments(parser, mock_request, chunks)
            return calls

        assert streaming_conversions(lines=40) == streaming_conversions(lines=400)

    @pytest.mark.parametrize("size", [1, 7])
    def test_repeated_closed_args_stream_non_streaming_arguments(
        self, mock_request, size
    ):
        """Covers a duplicate open key and a second call sharing the first pair."""
        mock_request.tools = [WRITE_TOOL]
        text = (
            LOOP_HEAD
            + LOOP_PAIRS * 20
            + "<arg_key>content</arg_key><arg_value>a > b"
            + CALL_TAIL
            + LOOP_HEAD.removeprefix(THINK_END)
            + TOOL_CALL_END
        )

        streamed = _stream_arguments(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, size),
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert len(result.tool_calls) == 2
        assert streamed == "".join(c.function.arguments for c in result.tool_calls)

    def test_closed_pairs_are_parsed_once(self, mock_request, monkeypatch):
        """Streaming cost must not grow with the closed pairs already seen."""
        mock_request.tools = [WRITE_TOOL]
        closed_args = glm47_moe._closed_args
        matches = 0

        def counting_closed_args(*args):
            nonlocal matches
            for arg in closed_args(*args):
                matches += 1
                yield arg

        monkeypatch.setattr(glm47_moe, "_closed_args", counting_closed_args)
        text = LOOP_HEAD + MANY_PAIRS + TOOL_CALL_END
        _stream_arguments(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)), mock_request, _pieces(text, 4)
        )

        assert matches == len(list(closed_args(text, 0)))

    def test_single_pass_converts_each_call_once(self, mock_request):
        """A non-streaming parse must not convert the arguments per chunk."""
        mock_request.tools = [WRITE_TOOL]
        parser = Glm47MoeParser(make_mock_tokenizer(VOCAB))
        converter = parser._arg_converter
        assert converter is not None
        conversions = 0

        def counting_converter(*args):
            nonlocal conversions
            conversions += 1
            return converter(*args)

        parser._arg_converter = counting_converter
        text = LOOP_HEAD + MANY_PAIRS + TOOL_CALL_END
        _, _, tool_calls = parser.parse(text, mock_request, enable_auto_tools=True)

        assert tool_calls is not None and len(tool_calls) == 1
        assert conversions == 1

    def test_value_extender_stops_at_split_value_end(self):
        extend = _glm47_arg_value_extender("<arg_key>k</arg_key><arg_value>x")
        assert extend is not None
        assert [extend(d) for d in ['a"\n', "</arg_", "value>"]] == [
            'a\\"\\n',
            "</arg_",
            None,
        ]

    @pytest.mark.parametrize(
        "raw_args",
        [
            "<arg_key>k</arg_key><arg_value>x</arg_value>",
            (
                "<arg_key>k</arg_key><arg_value>1</arg_value>"
                "<arg_key>j</arg_key><arg_value>2</arg_value>"
                "<arg_key>k</arg_key><arg_value>3"
            ),
        ],
        ids=["closed_value", "repeated_key_not_last"],
    )
    def test_no_value_extender_unless_open_value_is_last(self, raw_args):
        assert _glm47_arg_value_extender(raw_args) is None
