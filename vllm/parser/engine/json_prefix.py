# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Incremental canonical rendering of a JSON value.

Tool parsers whose argument values arrive as raw text (e.g. GLM-4.7's
`<arg_value>...</arg_value>`) coerce an array or object argument with
`json.loads` and serialise the arguments with
`json.dumps(..., ensure_ascii=False)` once the value closes.
`CanonicalJsonPrefix` emits that serialisation while the raw text is still
arriving: each token as soon as its canonical form is known (string characters
as they arrive, numbers and literals once terminated), so the streamed text is
always a prefix of the final serialisation.

It stops emitting at the first input whose canonical form would not be a
prefix of the final one: invalid JSON, a non-finite number or a lone
surrogate. Object keys stream as they arrive too; a repeated key (`json.loads`
keeps the last value at the first key's position) stops the stream when it
closes. `consumed` is then the raw offset the emitted text covers.
"""

import json

import regex as re

_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_LITERALS = {"true": "true", "false": "false", "null": "null"}
_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_WHITESPACE = " \t\n\r"
_TOKEN_CHARS = frozenset("+-.0123456789eEtrufalsn")


def _canonical_char(ch: str) -> str:
    if ch == '"' or ch == "\\" or ord(ch) < 0x20:
        return json.dumps(ch, ensure_ascii=False)[1:-1]
    return ch


class CanonicalJsonPrefix:
    """Streams `json.dumps(json.loads(text), ensure_ascii=False)`."""

    __slots__ = (
        "ok",
        "done",
        "consumed",
        "_seen",
        "_stack",
        "_token",
        "_string",
        "_key",
        "_escape",
        "_high",
    )

    def __init__(self) -> None:
        self.ok = True
        self.done = False
        # Raw characters fully represented by the emitted text.
        self.consumed = 0
        self._seen = 0
        # Containers: [kind, state, keys]; kind "[" or "{", state one of
        # "first" (just opened), "value" (after ","/":"), "after" (after a
        # value), "key" (object, after ","), "colon" (object, after a key).
        self._stack: list[list] = []
        self._token = ""
        self._string = False
        self._key: list[str] | None = None
        self._escape: str | None = None
        self._high: int | None = None

    def feed(self, text: str) -> str:
        """Consume the next raw characters; return the newly emitted text."""
        out: list[str] = []
        for ch in text:
            if not self.ok:
                break
            self._seen += 1
            if self._string:
                self._feed_string(ch, out)
            else:
                self._feed_structure(ch, out)
        return "".join(out)

    def _fail(self) -> None:
        self.ok = False

    def _mark(self) -> None:
        self.consumed = self._seen

    # ── Strings ────────────────────────────────────────────────────────
    def _emit_char(self, ch: str, out: list[str]) -> None:
        if self._key is not None:
            self._key.append(ch)
        out.append(_canonical_char(ch))
        self._mark()

    def _feed_string(self, ch: str, out: list[str]) -> None:
        if self._escape is not None:
            self._feed_escape(ch, out)
        elif ch == "\\":
            self._escape = ""
        elif ch == '"':
            if self._high is not None:
                return self._fail()
            self._string = False
            self._close_string(out)
        elif ord(ch) < 0x20 or self._high is not None:
            self._fail()
        else:
            self._emit_char(ch, out)

    def _feed_escape(self, ch: str, out: list[str]) -> None:
        assert self._escape is not None
        if self._escape == "":
            if ch == "u":
                self._escape = "u"
                return
            decoded = _ESCAPES.get(ch)
            if decoded is None or self._high is not None:
                return self._fail()
            self._escape = None
            return self._emit_char(decoded, out)
        if ch not in "0123456789abcdefABCDEF":
            return self._fail()
        self._escape += ch
        if len(self._escape) < 5:
            return
        code = int(self._escape[1:], 16)
        self._escape = None
        if self._high is not None:
            if not 0xDC00 <= code <= 0xDFFF:
                return self._fail()
            code = 0x10000 + ((self._high - 0xD800) << 10) + (code - 0xDC00)
            self._high = None
        elif 0xD800 <= code <= 0xDBFF:
            self._high = code
            return
        elif 0xDC00 <= code <= 0xDFFF:
            return self._fail()
        self._emit_char(chr(code), out)

    def _close_string(self, out: list[str]) -> None:
        if self._key is not None:
            key = "".join(self._key)
            self._key = None
            frame = self._stack[-1]
            if key in frame[2]:
                return self._fail()
            frame[2].add(key)
            frame[1] = "colon"
        else:
            self._value_done()
        out.append('"')
        self._mark()

    # ── Structure ─────────────────────────────────────────────────────
    def _expects_value(self) -> bool:
        if not self._stack:
            return not self.done
        kind, state = self._stack[-1][0], self._stack[-1][1]
        return state == "value" or (kind == "[" and state == "first")

    def _value_done(self) -> None:
        if self._stack:
            self._stack[-1][1] = "after"
        else:
            self.done = True

    def _flush_token(self, out: list[str]) -> bool:
        token, self._token = self._token, ""
        if token in _LITERALS:
            out.append(_LITERALS[token])
        elif _NUMBER.fullmatch(token):
            value = json.loads(token)
            if isinstance(value, float) and (
                value != value or value in (float("inf"), float("-inf"))
            ):
                self._fail()
                return False
            out.append(json.dumps(value))
        else:
            self._fail()
            return False
        self._value_done()
        return True

    def _feed_structure(self, ch: str, out: list[str]) -> None:
        if self._token:
            if ch in _TOKEN_CHARS:
                self._token += ch
                return
            if not self._flush_token(out):
                return
            self._mark_before_current()
        if ch in _WHITESPACE:
            if not self._token:
                self._mark()
            return
        if self.done:
            return self._fail()
        frame = self._stack[-1] if self._stack else None
        state = frame[1] if frame else None
        if self._expects_value():
            if ch == '"':
                self._string = True
                out.append('"')
                self._mark()
            elif ch in "[{":
                self._stack.append([ch, "first", set()])
                out.append(ch)
                self._mark()
            elif ch in _TOKEN_CHARS:
                self._token = ch
            elif (
                ch == "]" and frame is not None and frame[0] == "[" and state == "first"
            ):
                self._close(out)
            else:
                self._fail()
            return
        assert frame is not None
        if frame[0] == "{" and state in ("first", "key"):
            if ch == '"':
                self._string = True
                self._key = []
                out.append('"')
                self._mark()
            elif ch == "}" and state == "first":
                self._close(out)
            else:
                self._fail()
        elif frame[0] == "{" and state == "colon":
            if ch != ":":
                return self._fail()
            frame[1] = "value"
            out.append(": ")
            self._mark()
        elif state == "after":
            if ch == ",":
                frame[1] = "key" if frame[0] == "{" else "value"
                out.append(", ")
                self._mark()
            elif ch == ("}" if frame[0] == "{" else "]"):
                self._close(out)
            else:
                self._fail()
        else:
            self._fail()

    def _mark_before_current(self) -> None:
        # A token ended at the previous character; the current one is next.
        self.consumed = self._seen - 1

    def _close(self, out: list[str]) -> None:
        kind = self._stack.pop()[0]
        out.append("}" if kind == "{" else "]")
        self._value_done()
        self._mark()
