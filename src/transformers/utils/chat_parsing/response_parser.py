# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from inspect import isfunction, ismethod
from typing import TYPE_CHECKING, Any

import numpy as np

import regex as re

from ..chat_template_utils import get_json_schema
from ..generic import to_py_obj
from .content_parsers import STREAMABLE_PARSERS, TYPED_STRUCTURED_PARSERS, process_field
from .response_templates import ResponseTemplate, ResponseTemplateField, load_response_template
from .token_ids import TokenIdDecoder, strip_markers


if TYPE_CHECKING:
    import torch


def _schema_types(schema: Any) -> tuple[str, ...]:
    if not isinstance(schema, dict):
        return ()
    declared = schema.get("type")
    types = [declared] if isinstance(declared, str) else []
    if isinstance(declared, list):
        types.extend(t for t in declared if isinstance(t, str))
    for union_name in ("anyOf", "oneOf"):
        for choice in schema.get(union_name) or []:
            types.extend(_schema_types(choice))
    if schema.get("nullable") and "null" not in types:  # `nullable` is how get_json_schema marks Optionals
        types.append("null")
    return tuple(types)


def _matches_schema(value: Any, types: tuple[str, ...]) -> bool:
    if isinstance(value, bool):
        return "boolean" in types
    if isinstance(value, int):
        return "integer" in types or "number" in types
    if isinstance(value, float):
        return "number" in types
    if value is None:
        return "null" in types
    return ("object" if isinstance(value, dict) else "array" if isinstance(value, list) else "string") in types


def _coerce(raw: str, types: tuple[str, ...]) -> Any:
    for type_name in types:
        try:
            if type_name == "integer":
                try:
                    return int(raw)
                except ValueError:
                    # JSON Schema integers include whole numbers written as floats, e.g. "3.0"
                    number = float(raw)
                    if not number.is_integer():
                        continue
                    return int(number)
            if type_name == "number":
                number = float(raw)
                if number != number or number in (float("inf"), float("-inf")):
                    continue  # NaN / inf are not valid JSON numbers
                # Preserve ints when the source text had no fractional part.
                return int(number) if number.is_integer() and "." not in raw else number
            if type_name == "boolean" and raw.strip().lower() in ("true", "1", "false", "0"):
                return raw.strip().lower() in ("true", "1")
            if type_name == "null" and raw.strip() in ("null", "None"):
                return None
            if type_name in ("object", "array"):
                decoded = json.loads(raw)
                if isinstance(decoded, dict if type_name == "object" else list):
                    return decoded
        except ValueError:
            continue
    return raw  # `string` params, unknown types and failed casts all keep the original text


def parse_response(
    text: str | list[int] | np.ndarray | torch.Tensor,
    response_template: dict | ResponseTemplate,
    *,
    prefix: str | list[int] | np.ndarray | torch.Tensor | None = None,
    tools: list[dict | Callable] | None = None,
    tokenizer=None,
) -> dict:
    """The main function for response parsing when you don't want streaming. Takes generated output
    and the prompt prefix and parses them without streaming any events, then returns the parsed message.

    Pass `tools` (in the same format as `apply_chat_template` accepts) to cast tool-call arguments
    using the calling tool's JSON schema. Pass a fast `tokenizer` to parse token ids, see `ResponseParser`.
    """
    response_template = load_response_template(response_template)
    stream = ResponseParser(response_template, prefix=prefix, tools=tools, tokenizer=tokenizer)
    stream.feed(text)
    message, _ = stream.finalize()
    return message


class ResponseParser:
    """This class implements a streaming parser with a `response_template`. If you don't need streaming and
    just want to parse a complete message, use the `parse_response` function above. Streaming parsing emits
    events indicating when regions (message fields) are opened and closed, with the model writing to the region
    that is currently open.

    Usage:
        parser = ResponseParser(response_template, prefix=chat_prompt)
        for event in parser.initial_events:
            handle(event)
        for chunk in model_text_stream:
            for event in parser.feed(chunk):
                handle(event)
        message, final_events = parser.finalize()
        for event in final_events:
            handle(event)

    Pass `tools=` (in the same format as `apply_chat_template` accepts) to cast tool-call arguments
    using the calling tool's JSON schema as each region closes.

    Events can be either "region_open", "region_chunk", or "region_close".

    Pass a fast `tokenizer` to feed token ids instead of text, with the prompt's token ids as `prefix`. Control
    tokens (the ones `apply_chat_template(..., sanitize_control_tokens=True)` protects) then only match delimiters
    when they were generated as token ids: when the model spells one out with ordinary tokens, it stays text.

    ResponseParser requires the chat `prefix` (i.e. the chat history, the prefill before the current generation).
    This is because chat templates or assistant prefills can sometimes write part of the message, and if we
    only see the model output, and not the template, then we can't reliably parse the message in those cases.
    Any events produced while consuming the prefix are exposed as `initial_events`, so renderers can show
    prefill regions before the model writes anything; closed prefill regions also land in the output dict.
    """

    def __init__(
        self,
        response_template: dict | ResponseTemplate,
        prefix: str | list[int] | np.ndarray | torch.Tensor | None = None,
        *,
        tools: list[dict | Callable] | None = None,
        tokenizer=None,
    ):
        self._spec = load_response_template(response_template)
        if prefix is None:
            raise ValueError(
                "`ResponseParser`/`parse_response` requires `prefix` (the chat prompt sent to the model before "
                "generation), because chat templates often pre-write part of the assistant message (e.g. an "
                "opening `<think>` tag) that the parser must see to parse the output correctly. If the generation "
                'already contains the complete message, pass `prefix=""` to opt out explicitly.'
            )
        # Maps tool name -> schema `properties`, used to cast parsed tool-call arguments
        self._tool_params: dict[str, dict] = {}
        for tool in tools or []:
            if isfunction(tool) or ismethod(tool):
                tool = get_json_schema(tool)
            fn = tool.get("function", tool) if isinstance(tool, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                parameters = fn.get("parameters")
                properties = parameters.get("properties") if isinstance(parameters, dict) else None
                self._tool_params[fn["name"]] = properties if isinstance(properties, dict) else {}
        self._buffer: str = ""
        self._pos: int = 0
        self._output: dict[str, Any] = deepcopy(self._spec.defaults)
        self._implicit_name: str | None = self._spec.implicit
        # Unified current-region state: starts in the implicit region (or a
        # null sink if none was declared), and returns there after every close.
        # For explicit regions `_opened` flips to True eagerly on the open
        # match; for the implicit region it flips lazily on the first byte.
        self._current: str | None = self._implicit_name
        self._captures: dict[str, str] = {}
        self._body: str = ""
        self._opened: bool = False
        self._finalized: bool = False
        self._delimiters_patterns: dict[str | None, Any] = {}
        self.initial_events: list[dict] = []
        self._decoder = None
        if tokenizer is not None:
            self._decoder = TokenIdDecoder(tokenizer)
            if isinstance(prefix, str):
                prefix = tokenizer.encode(prefix, add_special_tokens=False)
            prefix = self._decoder.feed(to_py_obj(prefix)) + self._decoder.flush()
        if prefix:
            self._consume_prefix(prefix)

    def _consume_prefix(self, prefix: str) -> None:
        """Loads the prefix (the chat prefill sent to the model), right-truncates it to the start of the
        assistant message (as determined by start_anchor) and then runs the remainder through the parser.
        Events produced while processing the prefix are stashed on `initial_events` so callers can replay
        them into a renderer before feeding model output.

        Think of this as the "get the parser up to speed on the story so far" method.
        """
        truncated = self._spec.truncate_past_last_anchor(prefix)
        if not truncated:
            return
        self._buffer = truncated
        self._process(self.initial_events, eos=False)

    def feed(self, text: str | list[int] | np.ndarray | torch.Tensor) -> list[dict]:
        """Feeds more text/tokens from the model output into the tokenizer, and returns any events that result
        (regions entered or left). This is the method you want to call after each generation step."""
        if self._finalized:
            raise RuntimeError("ResponseParser already finalized")
        if self._decoder is not None:
            if isinstance(text, str):
                raise TypeError("This parser was created with a `tokenizer`, so `feed` takes token ids, not text.")
            text = self._decoder.feed(to_py_obj(text))
        if text:
            self._buffer += text
        events: list[dict] = []
        self._process(events, eos=False)
        return events

    def finalize(self) -> tuple[dict, list[dict]]:
        """Close the stream and return the final message dict together with
        any finalization events. This is necessary because some regions may only
        end at the end of the sequence, so you won't see the event telling you they're
        ready until the sequence is finalized."""

        def _is_empty(v: Any) -> bool:
            return v is None or (isinstance(v, (list, dict, str)) and not v)

        if self._finalized:
            raise RuntimeError("ResponseParser already finalized")
        if self._decoder is not None:
            self._buffer += self._decoder.flush()
        events: list[dict] = []
        self._process(events, eos=True)
        missing = [n for n, f in self._spec.fields.items() if not f.optional and n not in self._output]
        if missing:
            raise ValueError(f"Required response_template fields missing from parsed output: {missing}")
        defaults = self._spec.defaults
        self._output = {k: v for k, v in self._output.items() if k in defaults or not _is_empty(v)}
        self._finalized = True
        return self._output, events

    def _process(self, events: list[dict], eos: bool) -> None:
        if not eos and self._no_delimiter_in_new_text():
            self._accumulate(events, self._buffer[self._pos :])
            self._pos = len(self._buffer)
            return
        while True:
            watch = self._watchlist()
            best, hold_start = self._scan(watch, eos)

            if best is not None:
                kind, field, m = best
                if m.start() > self._pos:
                    self._accumulate(events, self._buffer[self._pos : m.start()])
                self._pos = m.end()
                if kind == "open":
                    self._close_current(events)
                    self._open_explicit(events, field, m)
                else:  # "close" (of the open explicit region, or of the implicit region)
                    had_content = self._opened
                    # Named groups in the close pattern join the open pattern's captures in the transform
                    # scope. priority: close captures > open captures
                    self._captures.update({k: v for k, v in m.groupdict().items() if v is not None})
                    self._close_current(events)
                    # Zero-width close on an already-empty region would just
                    # re-fire next iteration -- bail out to make progress.
                    if not had_content and m.start() == m.end():
                        break
                continue

            # No committable match in the current buffer.
            if eos:
                if self._pos < len(self._buffer):
                    self._accumulate(events, self._buffer[self._pos :])
                    self._pos = len(self._buffer)
                self._close_current(events)
                break
            # Stream everything up to the earliest still-pending delimiter. When
            # nothing is pending `hold_start == len(self._buffer)`, so this flushes
            # the whole buffer; otherwise we hold the (possibly partial) delimiter
            # bytes back until more input resolves them.
            if hold_start > self._pos:
                self._accumulate(events, self._buffer[self._pos : hold_start])
                self._pos = hold_start
            break

    def _no_delimiter_in_new_text(self) -> bool:
        """Whether the text not processed yet holds no delimiter of `_watchlist`, whole or begun: it then all goes to
        the current region. One search of the delimiters joined, instead of `_scan`'s one per delimiter."""
        pattern = self._delimiters_pattern()
        if pattern is None or self._pos == len(self._buffer):
            return False
        match = pattern.search(self._buffer, self._pos, partial=True)
        return match is None or match.start() == len(self._buffer)

    def _delimiters_pattern(self) -> Any:
        """The delimiters of `_watchlist` as one pattern, made once per region. `None` when they can't be joined: with
        different flags."""
        if self._current not in self._delimiters_patterns:
            delimiters = [field.open_re if kind == "open" else field.close_re for kind, field in self._watchlist()]
            joined = None
            if len({delimiter.flags for delimiter in delimiters}) == 1:
                joined = re.compile(
                    "|".join(f"(?:{delimiter.pattern})" for delimiter in delimiters), delimiters[0].flags
                )
            self._delimiters_patterns[self._current] = joined
        return self._delimiters_patterns[self._current]

    def _watchlist(self) -> list[tuple[str, ResponseTemplateField]]:
        """Patterns we care about right now: the close of the currently-open
        explicit region, or -- if we're in the implicit/null region -- every
        explicit open plus the implicit's own close (if any)."""
        if self._current is not None and self._current != self._implicit_name:
            field = self._spec.fields[self._current]
            return [("close", field)] if field.close_re is not None else []
        watch: list[tuple[str, ResponseTemplateField]] = []
        for field in self._spec.fields.values():
            if field.open_re is not None:
                watch.append(("open", field))
        if self._implicit_name is not None:
            impl = self._spec.fields[self._implicit_name]
            if impl.close_re is not None:
                watch.append(("close", impl))
        return watch

    def _scan(
        self, watch: list[tuple[str, ResponseTemplateField]], eos: bool
    ) -> tuple[tuple[str, ResponseTemplateField, Any] | None, int]:
        """Single pass over the watched delimiters, using the `regex` module's
        partial matching to decide -- per delimiter -- whether it can be committed
        now or must be held. Returns `(best, hold_start)`:

        * `best` is the earliest-starting delimiter we can safely commit *now*
          (longest on ties, opens before closes), or `None`.
        * `hold_start` is the leftmost buffer position occupied by a still-pending
          match: a partial (incomplete) delimiter, or a complete one ending at the
          buffer edge that more input could still grow. Bytes before it are safe to
          emit; bytes from it onward must be held. It stays `len(self._buffer)` when
          nothing is pending, letting the caller flush the whole buffer.

        A complete match is committable only if it starts strictly before
        `hold_start` -- otherwise an earlier (or co-located) pending delimiter could
        turn out to be the real one. At EOS nothing can grow, so partial matching is
        skipped and every complete match is committable.

        (The `regex` module always reports the empty string as a live prefix, so a
        partial search with no real match returns a zero-width match at the buffer
        end; that lands in the pending branch with `start == len(self._buffer)`, a
        no-op for `hold_start`.)
        """
        best_key: tuple | None = None
        best: tuple[str, ResponseTemplateField, Any] | None = None
        hold_start = len(self._buffer)
        for kind, field in watch:
            # The watchlist only includes fields whose delimiter regex is set, so pattern is never None here.
            pattern = field.open_re if kind == "open" else field.close_re
            if eos:
                m = pattern.search(self._buffer, self._pos)
            else:
                m = pattern.search(self._buffer, self._pos, partial=True)
            if m is None:
                continue
            if not eos and (m.partial or self._can_grow(kind, field, m)):
                # Pending: can't commit, and blocks emitting from its start onward.
                hold_start = min(hold_start, m.start())
                continue
            key = (m.start(), -(m.end() - m.start()), 0 if kind == "open" else 1, field.name)
            if best_key is None or key < best_key:
                best_key, best = key, (kind, field, m)
        # A committable match co-located with or after a pending one must wait too:
        # the pending delimiter starts no later and might be the one that fires.
        if best is not None and best[2].start() >= hold_start:
            best = None
        return best, hold_start

    def _can_grow(self, kind: str, field: ResponseTemplateField, m: Any) -> bool:
        r"""Whether a *complete* match ending at the current buffer edge could still
        change as more input arrives -- in which case we defer rather than commit. A
        literal match ending before the edge has already seen its terminating byte and
        is final, but a regex match there can still lean on an end-of-input assertion
        (`$` also matches just before a trailing newline, and `\Z` can sit inside a
        lookahead), so it is only final if it survives the buffer being extended. At
        the edge: zero-width matches (`$` / `\Z`) are only real at true EOS; a
        fully-present literal that no other literal in its set extends cannot grow
        (the fast path that keeps literal delimiters zero-latency); anything else
        (regex delimiters, prefix-overlapping literal lists) might."""
        literals, can_extend = (
            (field.open_literals, field.open_literal_can_extend)
            if kind == "open"
            else (field.close_literals, field.close_literal_can_extend)
        )
        if m.end() != len(self._buffer):
            if literals is not None:
                return False
            # We pretend the stream continues with a character that is neither a newline nor the end of
            # input. If the match moves or its captures change, it was relying on the current buffer edge.
            pattern = field.open_re if kind == "open" else field.close_re
            extended = pattern.match(self._buffer + "\x00", m.start())
            return extended is None or extended.span() != m.span() or extended.groupdict() != m.groupdict()
        if m.start() == m.end():
            return True
        return literals is None or can_extend

    def _accumulate(self, events: list[dict], text: str) -> None:
        """Route `text` into the currently active region. When the current
        region is the null sink (no implicit declared, no explicit open), we
        silently discard. Every routed chunk emits a `region_chunk` event so
        consumers can render live; `dirty=True` flags chunks from structured
        parsers (json, xml-inline, kv-lines, python-call-list) whose raw bytes will only be
        parsed into the final value on close."""
        if not text or self._current is None:
            return
        field = self._spec.fields[self._current]
        if not self._opened:
            events.append({"type": "region_open", "field": self._current})
            self._opened = True
        self._body += text
        dirty = field.content not in STREAMABLE_PARSERS
        if self._decoder is not None:
            text = strip_markers(text)
        events.append({"type": "region_chunk", "field": self._current, "text": text, "dirty": dirty})

    def _open_explicit(self, events: list[dict], field: ResponseTemplateField, m: Any) -> None:
        self._current = field.name
        self._captures = {k: v for k, v in m.groupdict().items() if v is not None}
        self._body = ""
        self._opened = True
        events.append({"type": "region_open", "field": field.name})

    def _close_current(self, events: list[dict]) -> None:
        """Close the current region and reset to the implicit/null region.
        Skipped (aside from the reset) when the current region never opened --
        avoids vacuous open/close pairs at every explicit boundary."""
        if self._current is None or not self._opened:
            self._reset_to_implicit()
            return
        field = self._spec.fields[self._current]
        value = process_field(self._body, field, self._captures)
        if self._decoder is not None:
            value = strip_markers(value)
        # With `value_parser_by` the model's own output says how to read each value, which the tool schema must not undo
        if self._tool_params and "value_parser_by" not in field.content_args:
            # The same field with its values read as text, to recast from it a guess the schema contradicts
            raw = None
            if "value_parser" in field.content_args:
                # Keep the value_parser's own `strip`, or a padded value reaches the schema cast with its whitespace
                strip = (field.content_args["value_parser"].get("args") or {}).get("strip", True)
                content_args = {**field.content_args, "value_parser": {"name": "text", "args": {"strip": strip}}}
                try:
                    raw = process_field(self._body, replace(field, content_args=content_args), self._captures)
                except ValueError:
                    raw = None
                if self._decoder is not None:
                    raw = strip_markers(raw)
            value = self._coerce_tool_calls(value, typed=field.content in TYPED_STRUCTURED_PARSERS, raw=raw)
        if field.join is not None:
            if not isinstance(value, str):
                raise ValueError(
                    f"Field '{field.name}': 'join' requires each match to parse to a string, "
                    f"got {type(value).__name__}."
                )
            previous = self._output.get(self._current)
            self._output[self._current] = value if previous is None else previous + field.join + value
        elif field.repeats:
            self._output.setdefault(self._current, []).append(value)
        else:
            self._output[self._current] = value
        events.append({"type": "region_close", "field": self._current, "value": value})
        self._reset_to_implicit()

    def _coerce_tool_calls(self, value: Any, *, typed: bool = False, raw: Any = None) -> Any:
        if isinstance(value, list):
            raws = raw if isinstance(raw, list) and len(raw) == len(value) else [None] * len(value)
            return [self._coerce_tool_calls(item, typed=typed, raw=item_raw) for item, item_raw in zip(value, raws)]
        fn = value.get("function") if isinstance(value, dict) else None
        if not isinstance(fn, dict):
            return value
        name, arguments = fn.get("name"), fn.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return value
        raw_fn = raw.get("function") if isinstance(raw, dict) else None
        raw_arguments = raw_fn.get("arguments") if isinstance(raw_fn, dict) else None
        if not isinstance(raw_arguments, dict):
            raw_arguments = {}
        if properties := self._tool_params.get(name):
            for key, argument in arguments.items():
                if key not in properties or not (types := _schema_types(properties[key])):
                    continue
                if typed and "string" in types:
                    continue
                if isinstance(argument, str):
                    arguments[key] = _coerce(argument, types)
                elif isinstance(raw_arguments.get(key), str) and not _matches_schema(argument, types):
                    # The value_parser's guess contradicts the schema (e.g. a string param read as a number)
                    recast = _coerce(raw_arguments[key], types)
                    if _matches_schema(recast, types):
                        arguments[key] = recast
                elif isinstance(argument, list) and "array" not in types:
                    # duplicate keys collected by `merge_duplicates`
                    arguments[key] = [_coerce(item, types) if isinstance(item, str) else item for item in argument]
        return value

    def _reset_to_implicit(self) -> None:
        self._current = self._implicit_name
        self._captures = {}
        self._body = ""
        self._opened = False
