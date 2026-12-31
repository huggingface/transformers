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
"""
Handler for the /v1/responses endpoint (OpenAI Responses API).

Supports streaming (SSE) and non-streaming (JSON) responses.
"""

import json
import time
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from ...utils import logging
from ...utils.import_utils import is_serve_available


if is_serve_available():
    from fastapi import HTTPException
    from fastapi.responses import JSONResponse, StreamingResponse
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseContentPartAddedEvent,
        ResponseContentPartDoneEvent,
        ResponseCreatedEvent,
        ResponseError,
        ResponseErrorEvent,
        ResponseFailedEvent,
        ResponseFunctionCallArgumentsDoneEvent,
        ResponseFunctionToolCall,
        ResponseInProgressEvent,
        ResponseOutputItemAddedEvent,
        ResponseOutputItemDoneEvent,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseReasoningItem,
        ResponseReasoningTextDeltaEvent,
        ResponseReasoningTextDoneEvent,
        ResponseTextDeltaEvent,
        ResponseTextDoneEvent,
    )
    from openai.types.responses.response_create_params import ResponseCreateParamsStreaming
    from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails, ResponseUsage


from .utils import (
    BaseHandler,
    EventStream,
    ReasoningText,
    ToolCall,
    _StreamError,
    build_response_parser,
    parse_assistant_message,
    prompt_length,
)


if TYPE_CHECKING:
    from transformers import GenerationConfig

    from .model_manager import EngineClient


logger = logging.get_logger(__name__)


class TransformersResponseCreateParamsStreaming(ResponseCreateParamsStreaming, total=False):
    generation_config: str
    seed: int


UNUSED_RESPONSE_FIELDS = {
    "background",
    "include",
    "max_tool_calls",
    "previous_response_id",
    "prompt",
    "service_tier",
    "store",
    "text",
    "tool_choice",
    "top_logprobs",
    "truncation",
    "user",
}


class _ResponseStreamBuilder:
    """Builds SSE events for one streaming Responses API generation."""

    def __init__(self, *, request_id: str, response_defaults: dict):
        self._response_defaults = response_defaults
        self.resp_id = f"resp_{request_id}"
        self.msg_id = f"msg_{request_id}"
        self.reasoning_id = f"rs_{request_id}"
        self.seq = 0
        self.message_index = 0
        self.content = ""
        self.full_reasoning = ""
        self.reasoning_open = False
        self.message_open = False
        self.reasoning_item: ResponseReasoningItem | None = None
        self.message_item: ResponseOutputMessage | None = None
        self.tool_calls: list[ResponseFunctionToolCall] = []

    def _emit(self, event) -> str:
        sse = BaseHandler.chunk_to_sse(event)
        self.seq += 1
        return sse

    def _response(self, status: str, **extra) -> "Response":
        return Response(**self._response_defaults, status=status, **extra)

    def start_response(self) -> list[str]:
        return [
            self._emit(
                ResponseCreatedEvent(
                    type="response.created",
                    sequence_number=self.seq,
                    response=self._response("queued", output=[]),
                )
            ),
            self._emit(
                ResponseInProgressEvent(
                    type="response.in_progress",
                    sequence_number=self.seq,
                    response=self._response("in_progress", output=[]),
                )
            ),
        ]

    def start_reasoning(self) -> list[str]:
        # Leading reasoning always occupies output_index 0; interleaved reasoning is out of scope.
        self.reasoning_open = True
        self.reasoning_delta_template = BaseHandler.sse_template(
            BaseHandler.chunk_to_sse(
                ResponseReasoningTextDeltaEvent(
                    type="response.reasoning_text.delta",
                    item_id=self.reasoning_id,
                    sequence_number=-1,
                    output_index=0,
                    content_index=0,
                    delta="<text>",
                )
            ),
            delta="<text>",
            sequence_number=-1,
        )
        return [
            self._emit(
                ResponseOutputItemAddedEvent(
                    type="response.output_item.added",
                    sequence_number=self.seq,
                    output_index=0,
                    item=ResponseReasoningItem(
                        id=self.reasoning_id, type="reasoning", summary=[], content=[], status="in_progress"
                    ),
                )
            )
        ]

    def _delta(self, template: str, text: str) -> str:
        """The event of a token of text or reasoning, from its `template` (see `BaseHandler.sse_template`): one per
        token, so it isn't built as the others are (`_emit`)."""
        sse = template.format(delta=json.dumps(text, ensure_ascii=False), sequence_number=self.seq)
        self.seq += 1
        return sse

    def reasoning_delta(self, text: str) -> list[str]:
        self.full_reasoning += text
        return [self._delta(self.reasoning_delta_template, text)]

    def finish_reasoning(self) -> list[str]:
        self.reasoning_item = ResponseReasoningItem(
            id=self.reasoning_id,
            type="reasoning",
            summary=[],
            content=[{"type": "reasoning_text", "text": self.full_reasoning}],
            status="completed",
        )
        parts = [
            self._emit(
                ResponseReasoningTextDoneEvent(
                    type="response.reasoning_text.done",
                    item_id=self.reasoning_id,
                    sequence_number=self.seq,
                    output_index=0,
                    content_index=0,
                    text=self.full_reasoning,
                )
            ),
            self._emit(
                ResponseOutputItemDoneEvent(
                    type="response.output_item.done",
                    sequence_number=self.seq,
                    output_index=0,
                    item=self.reasoning_item,
                )
            ),
        ]
        self.reasoning_open = False
        return parts

    def start_message(self) -> list[str]:
        self.message_open = True
        self.message_index = int(self.reasoning_item is not None)
        self.text_delta_template = BaseHandler.sse_template(
            BaseHandler.chunk_to_sse(
                ResponseTextDeltaEvent(
                    type="response.output_text.delta",
                    item_id=self.msg_id,
                    sequence_number=-1,
                    output_index=self.message_index,
                    content_index=0,
                    delta="<text>",
                    logprobs=[],
                )
            ),
            delta="<text>",
            sequence_number=-1,
        )
        return [
            self._emit(
                ResponseOutputItemAddedEvent(
                    type="response.output_item.added",
                    sequence_number=self.seq,
                    output_index=self.message_index,
                    item=ResponseOutputMessage(
                        id=self.msg_id, type="message", status="in_progress", role="assistant", content=[]
                    ),
                )
            ),
            self._emit(
                ResponseContentPartAddedEvent(
                    type="response.content_part.added",
                    item_id=self.msg_id,
                    sequence_number=self.seq,
                    output_index=self.message_index,
                    content_index=0,
                    part=ResponseOutputText(type="output_text", text="", annotations=[]),
                )
            ),
        ]

    def text_delta(self, text: str) -> list[str]:
        self.content += text
        return [self._delta(self.text_delta_template, text)]

    def finish_message(self) -> list[str]:
        output_text_part = ResponseOutputText(type="output_text", text=self.content, annotations=[])
        self.message_item = ResponseOutputMessage(
            id=self.msg_id,
            type="message",
            status="completed",
            role="assistant",
            content=[output_text_part],
            annotations=[],  # type: ignore[call-arg]
        )
        parts = [
            self._emit(
                ResponseTextDoneEvent(
                    type="response.output_text.done",
                    item_id=self.msg_id,
                    sequence_number=self.seq,
                    output_index=self.message_index,
                    content_index=0,
                    text=self.content,
                    logprobs=[],
                )
            ),
            self._emit(
                ResponseContentPartDoneEvent(
                    type="response.content_part.done",
                    item_id=self.msg_id,
                    sequence_number=self.seq,
                    output_index=self.message_index,
                    content_index=0,
                    part=output_text_part,
                )
            ),
            self._emit(
                ResponseOutputItemDoneEvent(
                    type="response.output_item.done",
                    sequence_number=self.seq,
                    output_index=self.message_index,
                    item=self.message_item,
                )
            ),
        ]
        self.message_open = False
        return parts

    def tool_call(self, tc_id: str, name: str, arguments: str) -> list[str]:
        # Match the output order in completed(): optional reasoning, the assistant message, then tool calls.
        index = self.message_index + 1 + len(self.tool_calls)
        item = ResponseFunctionToolCall(
            id=tc_id,
            call_id=tc_id,
            type="function_call",
            name=name,
            arguments=arguments,
            status="completed",
        )
        self.tool_calls.append(item)
        return [
            self._emit(
                ResponseOutputItemAddedEvent(
                    type="response.output_item.added",
                    sequence_number=self.seq,
                    output_index=index,
                    item=item,
                )
            ),
            self._emit(
                ResponseFunctionCallArgumentsDoneEvent(
                    type="response.function_call_arguments.done",
                    sequence_number=self.seq,
                    item_id=tc_id,
                    output_index=index,
                    arguments=arguments,
                    name=name,
                )
            ),
            self._emit(
                ResponseOutputItemDoneEvent(
                    type="response.output_item.done",
                    sequence_number=self.seq,
                    output_index=index,
                    item=item,
                )
            ),
        ]

    def error(self, msg: str) -> list[str]:
        return [
            self._emit(ResponseErrorEvent(type="error", sequence_number=self.seq, message=msg)),
            self._emit(
                ResponseFailedEvent(
                    type="response.failed",
                    sequence_number=self.seq,
                    response=self._response(
                        "failed", output=[], error=ResponseError(code="server_error", message=msg)
                    ),
                )
            ),
        ]

    def completed(self, usage) -> list[str]:
        all_output: list = []
        if self.reasoning_item is not None:
            all_output.append(self.reasoning_item)
        all_output.append(self.message_item)
        all_output.extend(self.tool_calls)
        return [
            self._emit(
                ResponseCompletedEvent(
                    type="response.completed",
                    sequence_number=self.seq,
                    response=self._response("completed", output=all_output, usage=usage),
                )
            )
        ]


class ResponseHandler(BaseHandler):
    """Handler for the ``/v1/responses`` endpoint."""

    _valid_params_class = TransformersResponseCreateParamsStreaming
    _unused_fields = UNUSED_RESPONSE_FIELDS

    async def handle_request(self, body: dict, request_id: str) -> StreamingResponse | JSONResponse:
        """Validate, load model, dispatch to streaming or non-streaming.

        Args:
            body (`dict`): The raw JSON request body (OpenAI Responses API format).
            request_id (`str`): Unique request identifier (from header or auto-generated).

        Returns:
            `StreamingResponse | JSONResponse`: SSE stream or JSON depending on ``body["stream"]``.
        """
        self._validate_request(body)

        engine = self.model_manager.get_engine(body.get("model"), allow_adapter=True)
        inputs = await self.run_in_thread(self.render_messages, engine, self._normalize_input(body), body)
        generation_kwargs = self._build_generation_kwargs(body, engine.generation_config)
        streaming = body.get("stream", False)
        self._check_prompt_length(engine, inputs)
        self._log_request(request_id, engine, inputs, generation_kwargs, streaming, body)
        if streaming:
            return self._streaming(request_id, engine, body, inputs, generation_kwargs)
        else:
            return await self._non_streaming(request_id, engine, body, inputs, generation_kwargs)

    # ----- input conversion -----

    @staticmethod
    def _normalize_input(body: dict) -> list[dict]:
        """Normalize the Responses API ``input`` field into chat messages.

        The Responses API accepts multiple input formats. This method converts them
        into a structure close to what ``apply_chat_template`` expects (messages with
        ``role``, ``content``, ``tool_calls``, ``tool_call_id``). Further processing
        is done by ``get_processor_inputs_from_messages``.

        NOTE: if this conversion logic grows too complex, consider having separate
        ``get_processor_inputs_from_messages`` implementations for chat completions
        and the Responses API instead of funneling both through the same path.

        Formats handled:
            - **String** → single user message.
            - **Flat content list** (``input_text``, ``input_image``, no ``role``) → user message.
            - **Multi-turn list** — messages and tool call items (``function_call``,
              ``function_call_output``) from a previous response, converted via
              :meth:`_normalize_response_items`.

        If ``instructions`` is present, it is prepended as a system message.
        """
        inp = body["input"]
        instructions = body.get("instructions")

        if isinstance(inp, str):
            messages = [{"role": "user", "content": inp}]
        elif isinstance(inp, list):
            # Flat content list (single-turn, e.g. input_text/input_image). Items replayed from a previous response
            # (reasoning, function_call, function_call_output) have no role either, so the type is checked too.
            history_types = ("message", "reasoning", "function_call", "function_call_output")
            is_content_list = bool(inp) and all(
                isinstance(item, dict) and "role" not in item and "type" in item and item["type"] not in history_types
                for item in inp
            )
            if is_content_list:
                messages = [{"role": "user", "content": inp}]
            else:
                messages = ResponseHandler._normalize_response_items(inp)
        else:
            raise HTTPException(status_code=422, detail="'input' must be a string or list")

        if instructions:
            if messages and messages[0]["role"] == "system":
                messages[0]["content"] = instructions
            else:
                messages.insert(0, {"role": "system", "content": instructions})

        return messages

    @staticmethod
    def _normalize_response_items(items: list[dict]) -> list[dict]:
        """Convert a list of Responses API items into chat messages.

        Input items may be a mix of:
            - Messages (``EasyInputMessageParam`` with ``role``, or ``type: "message"``).
            - ``reasoning`` — buffered and attached as ``reasoning_content`` to the assistant turn that follows,
              whether it starts with a message or a ``function_call``.
            - ``function_call`` — merged as ``tool_calls`` onto the preceding assistant message.
            - ``function_call_output`` — converted to ``role: "tool"`` messages.
        """
        messages = []
        pending_reasoning = []

        for item in items:
            if not isinstance(item, dict):
                raise HTTPException(
                    status_code=422, detail=f"Each input item must be an object, got {type(item).__name__}"
                )
            item_type = item.get("type")

            if item_type == "reasoning":
                # Items with only a summary or encrypted content have no text to give to the chat template
                text = "".join(c["text"] for c in item.get("content") or [])
                if text:
                    pending_reasoning.append(text)
                continue

            if "role" in item:
                messages.append({"role": item["role"], "content": item.get("content", "")})

            elif item_type == "function_call":
                tc = {
                    "id": item["call_id"],
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                }
                if messages and messages[-1]["role"] == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(tc)
                else:
                    messages.append({"role": "assistant", "tool_calls": [tc]})

            elif item_type == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item["call_id"],
                        "content": item["output"],
                    }
                )

            else:
                raise HTTPException(status_code=422, detail=f"Unsupported input item type: {item_type!r}")

            # Reasoning goes on the assistant turn it precedes, and is dropped if another turn comes first
            if pending_reasoning and messages[-1]["role"] == "assistant":
                # The turn already has reasoning when more of it comes between two of its tool calls
                if "reasoning_content" in messages[-1]:
                    pending_reasoning.insert(0, messages[-1]["reasoning_content"])
                messages[-1]["reasoning_content"] = "\n\n".join(pending_reasoning)
            pending_reasoning = []

        return messages

    # ----- streaming -----

    def _streaming(
        self,
        request_id: str,
        engine: "EngineClient",
        body: dict,
        inputs: dict,
        generation_kwargs: dict,
    ) -> StreamingResponse:
        """Generate a streaming Responses API reply (SSE), decoded by a `Detokenizer`."""
        processor, model_id = engine.processor, self._served_name(engine, generation_kwargs)
        tools = self._normalize_tools(body.get("tools"))
        response_parser = build_response_parser(processor, engine.model_config, inputs["input_ids"], tools=tools)
        queue, streamer = engine.generate_streaming(inputs, generation_kwargs, response_parser=response_parser)
        input_len = prompt_length(inputs)

        response_defaults = {
            "id": f"resp_{request_id}",
            "created_at": time.time(),
            "model": model_id,
            "object": "response",
            # Required by pydantic
            "tools": [],
            "parallel_tool_calls": body.get("parallel_tool_calls", False),
            "tool_choice": "auto",
        }

        async def event_stream() -> AsyncGenerator[str, None]:
            builder = _ResponseStreamBuilder(request_id=request_id, response_defaults=response_defaults)
            try:
                yield "".join(builder.start_response())

                tool_call_index = 0
                done = False
                while not done:
                    new_outputs = await self.read_queue_outputs(queue)
                    parts: list[str] = []
                    for item in new_outputs:
                        if item is None:
                            done = True
                            break
                        if isinstance(item, _StreamError):
                            logger.error(f"Exception in response generation: {item.msg}")
                            parts.extend(builder.error(item.msg))
                            yield "".join(parts)
                            return
                        if isinstance(item, ToolCall):
                            if builder.reasoning_open:
                                parts.extend(builder.finish_reasoning())
                            # The assistant message precedes tools in the output and may receive more text later.
                            if not builder.message_open:
                                parts.extend(builder.start_message())
                            parts.extend(
                                builder.tool_call(
                                    f"{request_id}_tool_call_{tool_call_index}", item.name, item.arguments
                                )
                            )
                            tool_call_index += 1
                        elif isinstance(item, ReasoningText):
                            if not builder.reasoning_open:
                                parts.extend(builder.start_reasoning())
                            parts.extend(builder.reasoning_delta(item))
                        else:
                            if builder.reasoning_open:
                                parts.extend(builder.finish_reasoning())
                            if not builder.message_open:
                                parts.extend(builder.start_message())
                            parts.extend(builder.text_delta(item))

                    if parts:
                        yield "".join(parts)

                # Close any open reasoning, then ensure a message section exists.
                if builder.reasoning_open:
                    yield "".join(builder.finish_reasoning())
                if not builder.message_open:
                    yield "".join(builder.start_message())
                yield "".join(builder.finish_message())

                yield "".join(builder.completed(compute_usage(input_len, streamer.total_tokens)))
            finally:  # stops the generation if the client left
                streamer.cancel()

        return EventStream(event_stream(), media_type="text/event-stream")

    # ----- non-streaming -----

    async def _non_streaming(
        self,
        request_id: str,
        engine: "EngineClient",
        body: dict,
        inputs: dict,
        generation_kwargs: dict,
    ) -> JSONResponse:
        """Generate a non-streaming Responses API reply (single JSON)."""
        processor, model_id = engine.processor, self._served_name(engine, generation_kwargs)
        content, input_len, generated_ids = await engine.generate_non_streaming(inputs, generation_kwargs)

        content, reasoning_content, parsed_tool_calls = parse_assistant_message(
            processor,
            engine.model_config,
            generated_ids,
            input_ids=inputs["input_ids"],
            cleaned_content=content,
            tools=self._normalize_tools(body.get("tools")),
        )

        output_items = []
        if reasoning_content:
            output_items.append(
                ResponseReasoningItem(
                    id=f"rs_{request_id}",
                    type="reasoning",
                    summary=[],
                    content=[{"type": "reasoning_text", "text": reasoning_content}],
                    status="completed",
                )
            )

        output_items.append(
            ResponseOutputMessage(
                id=f"msg_{request_id}",
                type="message",
                status="completed",
                role="assistant",
                content=[ResponseOutputText(type="output_text", text=content, annotations=[])],
                annotations=[],  # type: ignore[call-arg]
            )
        )

        if parsed_tool_calls:
            for i, tc in enumerate(parsed_tool_calls):
                tc_id = f"{request_id}_tool_call_{i}"
                output_items.append(
                    ResponseFunctionToolCall(
                        id=tc_id,
                        call_id=tc_id,
                        type="function_call",
                        name=tc.name,
                        arguments=tc.arguments,
                        status="completed",
                    )
                )

        usage = compute_usage(input_len, len(generated_ids))
        response = Response(
            id=f"resp_{request_id}",
            created_at=time.time(),
            status="completed",
            model=model_id,
            output=output_items,
            object="response",
            usage=usage,
            # Required by pydantic
            tools=[],
            parallel_tool_calls=body.get("parallel_tool_calls", False),
            tool_choice="auto",
        )
        return JSONResponse(response.model_dump(exclude_none=True))

    # ----- helpers -----

    def _build_generation_kwargs(self, body: dict, model_generation_config: "GenerationConfig") -> dict:
        """Adds the Responses API params (``max_output_tokens``) to the shared ones."""
        generation_kwargs = super()._build_generation_kwargs(body, model_generation_config)

        if body.get("max_output_tokens") is not None:
            generation_kwargs["max_new_tokens"] = int(body["max_output_tokens"])

        return generation_kwargs


def compute_usage(input_tokens: int, output_tokens: int) -> ResponseUsage:
    """Build a ``ResponseUsage`` object for a Responses API reply.

    Args:
        input_tokens (`int`): Number of prompt tokens.
        output_tokens (`int`): Number of generated tokens.

    Returns:
        `ResponseUsage`: Usage statistics with zero-filled detail fields.
    """
    return ResponseUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        input_tokens_details=InputTokensDetails(
            cached_tokens=0,
            **{"cache_write_tokens": 0} if "cache_write_tokens" in InputTokensDetails.model_fields else {},
        ),
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
    )
