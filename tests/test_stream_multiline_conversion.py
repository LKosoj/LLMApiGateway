import json
from types import SimpleNamespace

import pytest
from starlette.responses import StreamingResponse

from tests._async_compat import run_async

from llm_gateway_core.chat.streaming import (
    _openai_stream_to_anthropic,
    _openai_stream_to_responses,
    _sanitize_openai_stream_think_tags,
)


@pytest.mark.parametrize("dialect", ["anthropic", "responses"])
@pytest.mark.parametrize("multiline", [False, True])
@pytest.mark.parametrize("sanitize", [False, True])
def test_stream_multiline_and_null_terminal_delta(dialect, multiline, sanitize):
    first = '{"id":"fixed","choices":[{"delta":{"content":"hello\\nworld"},"finish_reason":null}]}'
    if multiline:
        first = first.replace(',"choices"', ',\ndata: "choices"')
    terminal = json.dumps({"choices": [{"delta": None, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    wire = (f"data: {first}\r\n\r\ndata: {terminal}\r\n\r\ndata: [DONE]\r\n\r\n").encode()

    async def run():
        async def source():
            for i in range(0, len(wire), 7):
                yield wire[i:i + 7]
        request = SimpleNamespace(state=SimpleNamespace())
        response = StreamingResponse(source())
        if sanitize:
            response = _sanitize_openai_stream_think_tags(response, "model")
        converted = (_openai_stream_to_anthropic(request, response, "model") if dialect == "anthropic"
                     else _openai_stream_to_responses(response, "model", request=request))
        result = b"".join([chunk async for chunk in converted.body_iterator]).decode()
        events = [json.loads(line[6:]) for line in result.splitlines()
                  if line.startswith("data: {")]
        assert request.state.usage_tracker["prompt_tokens"] == 3
        assert request.state.usage_tracker["completion_tokens"] == 2
        if dialect == "anthropic":
            text = [event["delta"]["text"] for event in events
                    if event.get("type") == "content_block_delta" and event["delta"].get("type") == "text_delta"]
            assert "".join(text) == "hello\nworld"
            assert [event["delta"]["stop_reason"] for event in events if event["type"] == "message_delta"] == ["end_turn"]
            assert sum(event["type"] == "message_stop" for event in events) == 1
        else:
            text = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
            assert "".join(text) == "hello\nworld"
            completed = [event for event in events if event["type"] == "response.completed"]
            assert len(completed) == 1
            assert completed[0]["response"]["usage"]["input_tokens"] == 3
            assert result.count("data: [DONE]") == 1
    run_async(run())
