"""Stream converters surface an upstream stream that ended without a terminal event."""

from __future__ import annotations

import json

from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.accounting import ChatStreamDialect
from llm_gateway_core.chat.streaming import (
    _anthropic_stream_to_openai,
    _DirectChatStreamObservationBuilder,
    _openai_stream_to_anthropic,
    _openai_stream_to_responses,
    _sanitize_openai_json_object_stream,
    _sanitize_openai_stream_think_tags,
    _sanitize_openai_stream_tool_call_rescue,
)
from llm_gateway_core.middleware.response_observation import (
    TerminalReason,
    TerminalSignal,
    WireMode,
)
from llm_gateway_core.services.accounting import (
    AccountingReceipt,
    ProjectionStatus,
    SourceStatus,
)
from llm_gateway_core.services.stream_observation import SSEFramer
from llm_gateway_core.utils.usage_tracking import estimate_token_count
from tests._async_compat import run_async
from tests.test_chat_accounting_terminal import _build_observation, _start

TRUNCATED_CODE = "upstream_stream_truncated"


def _response(*chunks: bytes) -> StreamingResponse:
    async def body():
        for chunk in chunks:
            yield chunk

    return StreamingResponse(body(), media_type="text/event-stream")


def _openai_sse(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


def _anthropic_sse(event: str, payload: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()


def _read(response: StreamingResponse) -> str:
    async def run() -> str:
        parts = []
        async for chunk in response.body_iterator:
            parts.append(chunk if isinstance(chunk, bytes) else chunk.encode())
        return b"".join(parts).decode()

    return run_async(run())


def _data_frames(text: str) -> list[str]:
    frames = []
    for block in text.split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: "):
                frames.append(line[len("data: "):])
    return frames


def _anthropic_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        name = None
        data = None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if name is not None:
            events.append((name, data))
    return events


_ANTHROPIC_HEAD = (
    _anthropic_sse(
        "message_start",
        {"type": "message_start", "message": {"model": "claude", "usage": {"input_tokens": 3}}},
    ),
    _anthropic_sse(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ),
    _anthropic_sse(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
    ),
)


def _message_delta(stop_reason: str) -> bytes:
    return _anthropic_sse(
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 2}},
    )


# --- Anthropic upstream -> OpenAI client ---------------------------------------


def test_anthropic_to_openai_truncated_emits_error_without_done() -> None:
    text = _read(_anthropic_stream_to_openai(None, _response(*_ANTHROPIC_HEAD), "gateway-model"))
    frames = _data_frames(text)

    assert "[DONE]" not in frames
    last = json.loads(frames[-1])
    assert last == {
        "error": {
            "message": "Upstream stream ended before completion.",
            "type": "server_error",
            "code": TRUNCATED_CODE,
        }
    }
    for frame in frames[:-1]:
        assert json.loads(frame)["choices"][0]["finish_reason"] is None


def test_anthropic_to_openai_message_delta_stop_reason_without_message_stop_completes() -> None:
    source = _response(*_ANTHROPIC_HEAD, _message_delta("end_turn"))
    frames = _data_frames(_read(_anthropic_stream_to_openai(None, source, "gateway-model")))

    assert frames[-1] == "[DONE]"
    assert json.loads(frames[-2])["choices"][0]["finish_reason"] == "stop"


def test_anthropic_to_openai_complete_stream_unchanged() -> None:
    source = _response(
        *_ANTHROPIC_HEAD,
        _message_delta("end_turn"),
        _anthropic_sse("message_stop", {"type": "message_stop"}),
    )
    frames = _data_frames(_read(_anthropic_stream_to_openai(None, source, "gateway-model")))

    assert frames[-1] == "[DONE]"
    final = json.loads(frames[-2])
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["usage"]["completion_tokens"] == 2
    assert not any("error" in json.loads(frame) for frame in frames[:-1])


# --- OpenAI upstream -> Anthropic client ---------------------------------------


def test_openai_to_anthropic_truncated_emits_error_event() -> None:
    source = _response(_openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "Hel"}}]}))
    events = _anthropic_events(_read(_openai_stream_to_anthropic(None, source, "gateway-model")))
    names = [name for name, _data in events]

    assert names[-1] == "error"
    assert "message_stop" not in names
    error = events[-1][1]["error"]
    assert error["type"] == "api_error"
    assert error["code"] == TRUNCATED_CODE
    assert error["message"] == "Upstream stream ended before completion."


def test_openai_to_anthropic_done_without_finish_reason_completes() -> None:
    # An upstream ``[DONE]`` is a terminal even without a ``finish_reason``.
    source = _response(
        _openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "Hel"}}]}),
        b"data: [DONE]\n\n",
    )
    events = _anthropic_events(_read(_openai_stream_to_anthropic(None, source, "gateway-model")))
    names = [name for name, _data in events]

    assert "error" not in names
    assert names[-1] == "message_stop"


def test_openai_to_anthropic_regular_upstream_error_keeps_generic_message() -> None:
    source = _response(_openai_sse({"error": {"message": "boom", "type": "server_error"}}))
    events = _anthropic_events(_read(_openai_stream_to_anthropic(None, source, "gateway-model")))

    assert events[-1][0] == "error"
    assert events[-1][1]["error"] == {"type": "api_error", "message": "Upstream stream failed."}


def test_openai_to_anthropic_propagates_truncation_code_from_upstream_error_chunk() -> None:
    source = _response(
        _openai_sse({"error": {"message": "x", "type": "server_error", "code": TRUNCATED_CODE}})
    )
    events = _anthropic_events(_read(_openai_stream_to_anthropic(None, source, "gateway-model")))

    assert events[-1][1]["error"]["code"] == TRUNCATED_CODE


# --- OpenAI upstream -> Responses client ---------------------------------------


def _responses_events(text: str) -> list[object]:
    return [frame if frame == "[DONE]" else json.loads(frame) for frame in _data_frames(text)]


def test_openai_to_responses_truncated_emits_response_failed_and_done() -> None:
    source = _response(_openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "Hel"}}]}))
    events = _responses_events(_read(_openai_stream_to_responses(source, "gateway-model")))

    assert events[-1] == "[DONE]"
    failed = events[-2]
    assert failed["type"] == "response.failed"
    assert failed["response"]["error"]["code"] == TRUNCATED_CODE
    assert not any(isinstance(e, dict) and e.get("type") == "response.completed" for e in events)


def test_openai_to_responses_propagates_truncation_code_from_upstream_error_chunk() -> None:
    # Chain: Anthropic upstream -> _anthropic_stream_to_openai -> Responses client.
    anthropic_to_openai = _anthropic_stream_to_openai(None, _response(*_ANTHROPIC_HEAD), "gateway-model")
    events = _responses_events(_read(_openai_stream_to_responses(anthropic_to_openai, "gateway-model")))

    assert events[-1] == "[DONE]"
    assert events[-2]["type"] == "response.failed"
    assert events[-2]["response"]["error"] == {
        "code": TRUNCATED_CODE,
        "message": "Upstream stream ended before completion.",
    }


def test_openai_to_responses_regular_upstream_error_keeps_generic_code() -> None:
    source = _response(_openai_sse({"error": {"message": "boom"}}))
    events = _responses_events(_read(_openai_stream_to_responses(source, "gateway-model")))

    assert events[-2]["response"]["error"]["code"] == "upstream_stream_error"


def test_openai_to_responses_finish_reason_without_done_completes() -> None:
    source = _response(
        _openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}]})
    )
    events = _responses_events(_read(_openai_stream_to_responses(source, "gateway-model")))

    assert any(isinstance(e, dict) and e.get("type") == "response.completed" for e in events)
    assert not any(isinstance(e, dict) and e.get("type") == "response.failed" for e in events)


# --- Holding sanitizers release held text before the truncation error ----------


def _truncated_anthropic_text_stream(*texts: str) -> StreamingResponse:
    chunks = [_ANTHROPIC_HEAD[0], _ANTHROPIC_HEAD[1]]
    for text in texts:
        chunks.append(
            _anthropic_sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            )
        )
    return _anthropic_stream_to_openai(None, _response(*chunks), "gateway-model")


def _bill_client_stream(client_bytes: bytes):
    """Feed the client-facing SSE through the accounting owner; return
    (committed usage, client content text, events after the terminal)."""

    async def scenario():
        _, services, snapshot, _owner, handoff, observation = _build_observation(
            streaming=True,
            dialect=ChatStreamDialect.OPENAI,
        )
        builder = _DirectChatStreamObservationBuilder(
            dialect=ChatStreamDialect.OPENAI,
            provider="provider-a",
            model="model-a",
            cost_rate_registry=snapshot.cost_rate_registry,
            estimated_prompt_tokens=8,
        )
        handoff.publish_stream_observer(builder.observe, build_partial=builder.build_partial)
        committed = []

        async def commit(_reservation, event):
            committed.append(event)
            return AccountingReceipt(
                source_status=SourceStatus.ACCEPTED,
                projection_status=ProjectionStatus.APPLIED,
                event_id=event.event_id,
                billing_fingerprint=event.billing_fingerprint,
                usage_row_id=1,
            )

        services.accounting_service.commit.side_effect = commit
        start = _start(200, WireMode.SSE)
        framer = SSEFramer()
        events = list(framer.feed(client_bytes).events) + list(framer.finish().events)
        reason = None
        after_terminal = []
        for event in events:
            if reason is not None:
                after_terminal.append(event)
                continue
            reason = observation.classify_sse(start, event)
        assert reason is TerminalReason.UPSTREAM_ERROR
        await observation.finalizer.finalize(TerminalSignal(reason, start))
        assert len(committed) == 1
        return committed[0].usage, after_terminal

    return run_async(scenario())


def _client_content(text: str) -> str:
    parts = []
    for frame in _data_frames(text):
        payload = json.loads(frame)
        for choice in payload.get("choices") or []:
            content = (choice.get("delta") or {}).get("content")
            if isinstance(content, str):
                parts.append(content)
    return "".join(parts)


def _assert_held_text_billed(client_text: str, expected_content: str) -> None:
    frames = _data_frames(client_text)
    assert json.loads(frames[-1])["error"]["code"] == TRUNCATED_CODE
    assert _client_content(client_text) == expected_content
    usage, after_terminal = _bill_client_stream(client_text.encode())
    assert after_terminal == []
    assert usage.is_estimated is True
    assert usage.completion_tokens == estimate_token_count(expected_content, "model-a")


def test_tool_call_rescue_releases_held_dialect_text_before_truncation_error() -> None:
    held = '<tool_call>{"name": "lookup", "arguments": {"q": "' + "x" * 200
    source = _truncated_anthropic_text_stream("Sure. ", held)
    client = _read(_sanitize_openai_stream_tool_call_rescue(source, "gateway-model", {"lookup": {}}))

    assert '"tool_calls"' not in client
    _assert_held_text_billed(client, "Sure. " + held)


def test_think_filter_releases_held_text_before_truncation_error() -> None:
    source = _truncated_anthropic_text_stream("Answer is 42. ", "<thi")
    client = _read(_sanitize_openai_stream_think_tags(source, "gateway-model"))

    _assert_held_text_billed(client, "Answer is 42. <thi")


def test_json_fence_filter_releases_held_suffix_before_truncation_error() -> None:
    source = _truncated_anthropic_text_stream('```json\n{"answer": ', '"forty-two"}')
    client = _read(_sanitize_openai_json_object_stream(source, "gateway-model"))

    _assert_held_text_billed(client, '{"answer": "forty-two"}')


def _held_text_then_error_then_more(held: str) -> StreamingResponse:
    return _response(
        _openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": held}}]}),
        _openai_sse({"error": {"message": "mixed", "type": "server_error", "code": "mixed_script_word"}}),
        _openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "after"}, "finish_reason": "stop"}]}),
        b"data: [DONE]\n\n",
    )


def _assert_error_is_last(client_text: str, expected_content: str) -> None:
    frames = _data_frames(client_text)
    assert "[DONE]" not in frames
    assert json.loads(frames[-1])["error"]["code"] == "mixed_script_word"
    assert _client_content(client_text) == expected_content


def test_tool_call_rescue_stops_after_any_mid_stream_error() -> None:
    held = '<tool_call>{"name": "lookup"'
    source = _held_text_then_error_then_more(held)
    client = _read(_sanitize_openai_stream_tool_call_rescue(source, "gateway-model", {"lookup": {}}))

    _assert_error_is_last(client, held)


def test_think_filter_stops_after_any_mid_stream_error() -> None:
    source = _held_text_then_error_then_more("Answer <thi")
    client = _read(_sanitize_openai_stream_think_tags(source, "gateway-model"))

    _assert_error_is_last(client, "Answer <thi")


def test_json_fence_filter_stops_after_any_mid_stream_error() -> None:
    source = _held_text_then_error_then_more('```json\n{"answer": 42}')
    client = _read(_sanitize_openai_json_object_stream(source, "gateway-model"))

    _assert_error_is_last(client, '{"answer": 42}')


def test_openai_to_responses_length_emits_incomplete_with_usage() -> None:
    source = _response(
        _openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "length"}]}),
        _openai_sse({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}),
    )
    events = _responses_events(_read(_openai_stream_to_responses(source, "gateway-model")))
    assert events[-1] == "[DONE]"
    terminal = events[-2]
    assert terminal["type"] == "response.incomplete"
    assert terminal["response"]["status"] == "incomplete"
    assert terminal["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
    assert terminal["response"]["usage"]["input_tokens"] == 3
    assert terminal["response"]["output"][0]["content"][0]["text"] == "Hi"


def test_responses_finish_reasons_in_stream_and_regular_response() -> None:
    from llm_gateway_core.chat.dialects import _openai_response_to_responses

    for reason, status, detail in (
        ("content_filter", "incomplete", "content_filter"),
        ("length", "incomplete", "max_output_tokens"),
        ("stop", "completed", None),
    ):
        regular = _openai_response_to_responses(
            {"choices": [{"message": {"role": "assistant", "content": "Hi"}, "finish_reason": reason}]},
            "gateway-model",
        )
        source = _response(_openai_sse({"choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": reason}]}))
        terminal = _responses_events(_read(_openai_stream_to_responses(source, "gateway-model")))[-2]
        assert regular["status"] == terminal["response"]["status"] == status
        assert terminal["type"] == f"response.{status}"
        assert regular.get("incomplete_details") == terminal["response"].get("incomplete_details") == (
            {"reason": detail} if detail else None
        )
