import json

import pytest
from starlette.responses import StreamingResponse

from llm_gateway_core.chat.dialects import _openai_response_to_responses
from llm_gateway_core.chat.responses_upstream import responses_response_to_chat, responses_stream_to_chat
from llm_gateway_core.chat.streaming import _openai_stream_to_responses
from tests._async_compat import run_async


def test_refusal_non_stream_survives_responses_upstream_conversion():
    upstream = {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "refusal", "refusal": "Cannot help"},
    ]}]}
    chat = responses_response_to_chat(upstream)
    result = _openai_response_to_responses(chat, "model")
    assert result["output"][0]["content"] == [{"type": "refusal", "refusal": "Cannot help"}]


def test_refusal_keeps_text_and_tool_call():
    chat = {"choices": [{"message": {"content": "text", "refusal": "no", "tool_calls": [
        {"id": "call", "function": {"name": "f", "arguments": "{}"}},
    ]}}]}
    output = _openai_response_to_responses(chat, "model")["output"]
    assert output[0]["content"] == [
        {"type": "output_text", "text": "text", "annotations": []},
        {"type": "refusal", "refusal": "no"},
    ]
    assert output[1]["type"] == "function_call"


@pytest.mark.parametrize("responses_provider", [False, True])
def test_stream_refusal_survives_conversion(responses_provider):
    async def scenario():
        async def source():
            if responses_provider:
                for event in [
                    {"type": "response.refusal.delta", "delta": "Cannot "},
                    {"type": "response.refusal.delta", "delta": "help"},
                    {"type": "response.completed", "response": {"status": "completed", "output": [
                        {"type": "message", "content": [{"type": "refusal", "refusal": "Cannot help"}]},
                    ]}},
                ]:
                    yield f"data: {json.dumps(event)}\n\n".encode()
            else:
                for delta in ["Cannot ", "help"]:
                    yield f'data: {json.dumps({"choices": [{"delta": {"refusal": delta}}]})}\n\n'.encode()
                yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                yield b'data: [DONE]\n\n'
        response = StreamingResponse(source())
        if responses_provider:
            response = responses_stream_to_chat(response, "model")
        converted = _openai_stream_to_responses(response, "model")
        raw = b"".join([chunk async for chunk in converted.body_iterator]).decode()
        return [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]

    events = run_async(scenario())
    assert [event["delta"] for event in events if event["type"] == "response.refusal.delta"] == ["Cannot ", "help"]
    assert next(event for event in events if event["type"] == "response.refusal.done")["refusal"] == "Cannot help"
    completed = next(event for event in events if event["type"] == "response.completed")
    assert completed["response"]["output"][0]["content"] == [{"type": "refusal", "refusal": "Cannot help"}]


def test_synthetic_stream_emits_refusal():
    from llm_gateway_core.api.v1.responses_web_search import responses_chat_to_sse

    async def scenario():
        response = responses_chat_to_sse(
            {"choices": [{"message": {"content": None, "refusal": "Cannot help"}}]}, "model"
        )
        raw = b"".join([chunk async for chunk in response.body_iterator]).decode()
        return [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]

    events = run_async(scenario())
    assert next(event for event in events if event["type"] == "response.refusal.delta")["delta"] == "Cannot help"
    assert next(event for event in events if event["type"] == "response.refusal.done")["refusal"] == "Cannot help"
    completed = next(event for event in events if event["type"] == "response.completed")
    item = completed["response"]["output"][0]
    assert item["content"] == [{"type": "refusal", "refusal": "Cannot help"}]
    assert next(event for event in events if event["type"] == "response.refusal.delta")["item_id"] == item["id"]
    assert next(event for event in events if event["type"] == "response.refusal.done")["item_id"] == item["id"]


def test_stream_mixed_text_refusal_indices_match_completed_message():
    async def scenario():
        async def source():
            for delta in [{"content": "text"}, {"refusal": "no"}]:
                yield f'data: {json.dumps({"choices": [{"delta": delta}]})}\n\n'.encode()
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        response = _openai_stream_to_responses(StreamingResponse(source()), "model")
        raw = b"".join([chunk async for chunk in response.body_iterator]).decode()
        return [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    events = run_async(scenario())
    text = next(event for event in events if event["type"] == "response.output_text.delta")
    refusal = next(event for event in events if event["type"] == "response.refusal.delta")
    done = next(event for event in events if event["type"] == "response.refusal.done")
    item = next(event for event in events if event["type"] == "response.completed")["response"]["output"][0]
    assert text["output_index"] == refusal["output_index"] == done["output_index"] == 0
    assert text["content_index"] == 0 and refusal["content_index"] == done["content_index"] == 1
    assert text["item_id"] == refusal["item_id"] == done["item_id"] == item["id"]
    assert item["content"] == [
        {"type": "output_text", "text": "text", "annotations": []},
        {"type": "refusal", "refusal": "no"},
    ]
