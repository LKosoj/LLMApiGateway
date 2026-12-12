import json

import httpx
import openai
import pytest
from fastapi.responses import StreamingResponse

from llm_gateway_core.api.v1.responses_web_search import responses_chat_to_sse
from llm_gateway_core.chat.accounting import ChatStreamDialect
from llm_gateway_core.chat.streaming import _DirectChatStreamObservationBuilder, _openai_stream_to_responses
from llm_gateway_core.services.stream_observation import SSEEvent
from llm_gateway_core.utils.usage_tracking import estimate_token_count
from tests._async_compat import run_async


def _wire(response):
    async def consume():
        return b''.join([chunk async for chunk in response.body_iterator])
    return run_async(consume())


def _sdk(wire):
    client = openai.OpenAI(api_key='test', http_client=httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=wire)
    )))
    with client.responses.stream(model='model', input='hello') as stream:
        events = list(stream)
        result = stream.get_final_response()
    client.close()
    return events, result


@pytest.mark.parametrize('delta, expected', [
    ({'content': 'Hello world'}, 'message'),
    ({'refusal': 'Cannot help'}, 'message'),
    ({'tool_calls': [{'index': 0, 'id': 'call_1', 'function': {'name': 'lookup', 'arguments': '{"q":"abc"}'}}]}, 'function_call'),
    ({'reasoning_content': 'Thinking'}, 'message'),
])
def test_responses_stream_consumed_by_openai_sdk(delta, expected):
    async def body():
        yield ('data: ' + json.dumps({'id': 'resp_1', 'created': 123, 'choices': [{'delta': delta}]}) + '\n\n').encode()
        yield b'data: {"id":"resp_1","choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    events, result = _sdk(_wire(_openai_stream_to_responses(StreamingResponse(body()), 'model')))
    assert events[0].type == 'response.created'
    assert result.output[0].type == expected
    if "reasoning_content" in delta:
        assert result.output[0].phase == "commentary"
        assert result.output[0].content[0].annotations == []


@pytest.mark.parametrize('message', [
    {'role': 'assistant', 'content': 'Hello world'},
    {'role': 'assistant', 'content': 'Hello world', 'refusal': 'Cannot help'},
    {'role': 'assistant', 'content': 'Hello world', 'reasoning_content': 'Thinking'},
    {'role': 'assistant', 'content': None, 'refusal': 'Cannot help'},
    {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{"q":"abc"}'}}]},
])
def test_web_search_stream_consumed_by_openai_sdk(message):
    chat = {'id': 'resp_1', 'created': 123, 'model': 'model', 'choices': [{'message': message, 'finish_reason': 'stop'}]}
    events, result = _sdk(_wire(responses_chat_to_sse(chat, 'model')))
    assert events[0].type == 'response.created'
    assert result.output
    if "reasoning_content" in message:
        assert result.output[0].phase == "commentary"
        assert result.output[0].content[0].annotations == []


def _builder(dialect):
    return _DirectChatStreamObservationBuilder(dialect=dialect, provider='provider', model='model', cost_rate_registry={})


def test_chat_tool_arguments_estimated_only_when_usage_missing():
    arguments = '{"query":"a long text to search"}'
    for usage in (None, {'prompt_tokens': 2, 'completion_tokens': 3, 'total_tokens': 5}):
        builder = _builder(ChatStreamDialect.OPENAI)
        builder.observe(SSEEvent(data=json.dumps({'choices': [{'delta': {'tool_calls': 42}}]})))
        for part in (arguments[:10], arguments[10:]):
            builder.observe(SSEEvent(data=json.dumps({'choices': [{'delta': {'tool_calls': [{'function': {'arguments': part}}]}}]})))
        if usage:
            builder.observe(SSEEvent(data=json.dumps({'usage': usage})))
        result = builder.observe(SSEEvent(data='[DONE]', done=True))
        assert result.usage.completion_tokens == (3 if usage else estimate_token_count(arguments, 'model'))


@pytest.mark.parametrize('initial, final', [(0, None), (1, None), (1, 2), (0, 0)])
def test_partial_anthropic_output_estimate_until_final_usage(initial, final):
    builder = _builder(ChatStreamDialect.ANTHROPIC)
    builder.observe(SSEEvent(event='message_start', data=json.dumps({'type': 'message_start', 'message': {'usage': {'input_tokens': 2, 'output_tokens': initial}}})))
    text = 'A long response with several words and more tokens.'
    builder.observe(SSEEvent(event='content_block_delta', data=json.dumps({'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': text}})))
    if final is not None:
        builder.observe(SSEEvent(event='message_delta', data=json.dumps({'type': 'message_delta', 'usage': {'output_tokens': final}})))
    assert builder.build_partial().usage.completion_tokens == (final if final is not None else estimate_token_count(text, 'model'))


def test_response_id_stays_stable_if_upstream_id_arrives_late():
    async def body():
        yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        yield b'data: {"id":"late_id","choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    events, result = _sdk(_wire(_openai_stream_to_responses(StreamingResponse(body()), 'model')))
    assert events[0].response.id == result.id
    assert result.id != 'late_id'
