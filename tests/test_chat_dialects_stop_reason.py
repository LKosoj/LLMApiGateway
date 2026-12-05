"""Stop-reason mapping between OpenAI and Anthropic dialects (tool_use / refusal)."""

from __future__ import annotations

import json

import pytest
from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.dialects import (
    _anthropic_response_to_openai,
    _map_finish_reason_to_anthropic,
    _openai_response_to_anthropic,
)
from llm_gateway_core.chat.streaming import (
    _anthropic_stream_to_openai,
    _openai_stream_to_anthropic,
)
from tests._async_compat import run_async

_TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "lookup", "arguments": '{"q":"x"}'},
}


def _response(*chunks: bytes) -> StreamingResponse:
    async def body():
        for chunk in chunks:
            yield chunk

    return StreamingResponse(body(), media_type="text/event-stream")


def _read(response: StreamingResponse) -> str:
    async def run() -> str:
        parts = []
        async for chunk in response.body_iterator:
            parts.append(chunk if isinstance(chunk, bytes) else chunk.encode())
        return b"".join(parts).decode()

    return run_async(run())


def _openai_sse(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [
        ("content_filter", "refusal"),
        ("function_call", "tool_use"),
        ("stop", "end_turn"),
        ("length", "max_tokens"),
        ("tool_calls", "tool_use"),
        (None, None),
    ],
)
def test_map_finish_reason_to_anthropic_extended(finish_reason, expected) -> None:
    assert _map_finish_reason_to_anthropic(finish_reason) == expected


def test_anthropic_refusal_maps_to_content_filter() -> None:
    converted = _anthropic_response_to_openai(
        {
            "id": "msg_1",
            "model": "claude",
            "content": [{"type": "text", "text": "no"}],
            "stop_reason": "refusal",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
        "gateway-model",
    )

    assert converted["choices"][0]["finish_reason"] == "content_filter"


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [("stop", "tool_use"), (None, "tool_use"), ("tool_calls", "tool_use"), ("length", "max_tokens")],
)
def test_openai_response_with_tool_calls_maps_stop_reason(finish_reason, expected) -> None:
    converted = _openai_response_to_anthropic(
        {
            "id": "c1",
            "choices": [
                {
                    "message": {"role": "assistant", "content": None, "tool_calls": [_TOOL_CALL]},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
        "gateway-model",
    )

    assert converted["stop_reason"] == expected


def _anthropic_stream_stop_reason(chunks: list[bytes]) -> str:
    text = _read(_openai_stream_to_anthropic(None, _response(*chunks), "gateway-model"))
    for block in text.split("\n\n"):
        if block.startswith("event: message_delta"):
            data = block.split("\n", 1)[1][len("data: "):]
            return json.loads(data)["delta"]["stop_reason"]
    raise AssertionError("no message_delta event")


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [("stop", "tool_use"), ("length", "max_tokens")],
)
def test_openai_stream_to_anthropic_tool_calls_maps_stop_reason(finish_reason, expected) -> None:
    chunks = [
        _openai_sse(
            {
                "id": "c1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "lookup", "arguments": "{}"},
                                }
                            ]
                        },
                    }
                ],
            }
        ),
        _openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}),
    ]

    assert _anthropic_stream_stop_reason(chunks) == expected


def test_openai_stream_to_anthropic_content_filter_maps_to_refusal() -> None:
    chunks = [
        _openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "no"}}]}),
        _openai_sse({"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]}),
    ]

    assert _anthropic_stream_stop_reason(chunks) == "refusal"


def test_anthropic_stream_refusal_maps_to_content_filter() -> None:
    def sse(event: str, payload: dict) -> bytes:
        return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()

    source = _response(
        sse("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 1}}}),
        sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "refusal"}}),
        sse("message_stop", {"type": "message_stop"}),
    )
    text = _read(_anthropic_stream_to_openai(None, source, "gateway-model"))
    frames = [line[len("data: "):] for line in text.split("\n") if line.startswith("data: ")]

    assert frames[-1] == "[DONE]"
    assert json.loads(frames[-2])["choices"][0]["finish_reason"] == "content_filter"
