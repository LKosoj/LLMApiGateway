import json
import logging

import pytest

from llm_gateway_core.chat.dialects import _responses_request_to_openai_payload
from llm_gateway_core.chat.dispatch import dispatch_chat_request
from llm_gateway_core.chat.responses_upstream import chat_request_to_responses
from llm_gateway_core.services.request_handler import _make_streaming_request
from llm_gateway_core.services.stream_observation import StreamObservationCapacity
from tests._async_compat import run_async
from tests.test_chat_dispatch_strategy import _lkgp_state, _request, _rule
from tests.test_retry_after_handling import _FakeStreamingClient


def _event(payload):
    return b'data: ' + json.dumps(payload).encode() + b'\n\n'


async def _stream(chunks):
    return await _make_streaming_request(
        _FakeStreamingClient(chunks), 'https://p.example', {}, {},
        stream_observation_capacity=StreamObservationCapacity(max_items=16, max_bytes=65536),
        stream_event_max_bytes=4096,
    )


async def _dispatch(request, attempt):
    return await dispatch_chat_request(
        request, {'model': 'gw', 'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True},
        enforce_model_access=False, attempt_model_fallback_rule_hook=attempt,
        logging_hook=logging, dispatch_chat_request_hook=None,
    )


def test_responses_round_trip_preserves_verbosity_and_format():
    text = {'verbosity': 'high', 'format': {'type': 'json_schema', 'name': 'answer', 'schema': {'type': 'object'}}}
    chat, _ = _responses_request_to_openai_payload({'model': 'gw', 'input': 'hello', 'text': text})
    assert chat_request_to_responses(chat)['text'] == text


@pytest.mark.parametrize('ending, remembered', [
    ([b'data: [DONE]\n\n'], True),
    ([_event({'error': {'message': 'failed'}})], False),
    ([], False),
    ([b'data: [DONE]\n\n'], None),
])
def test_lkgp_remembers_only_completed_stream(ending, remembered):
    async def scenario():
        request = _request(_rule('lkgp'), state={'api_key_id': 1})
        attempted = []
        chunks = [_event({'choices': [{'index': 0, 'delta': {'content': 'hello'}}]})] + ending

        async def attempt(_request, _client, _providers, _model, _body, rule, _streaming, *_args, **kwargs):
            attempted.append(rule['model'])
            number = kwargs.get('attempt_number_start', 1) + 1
            if rule['model'] == 'expensive':
                return None, 'HTTP 400', number
            response, error = await _stream(chunks)
            return response, error, number

        response = await _dispatch(request, attempt)
        assert attempted == ['expensive', 'cheap']
        assert _lkgp_state(request).last_good_target(('user:1', 'gw')) is None
        if remembered is None:
            await anext(response.body_iterator)
            await response.body_iterator.aclose()
        else:
            _ = [chunk async for chunk in response.body_iterator]
        assert attempted == ['expensive', 'cheap']
        assert _lkgp_state(request).last_good_target(('user:1', 'gw')) == (('p', 'cheap') if remembered else None)
        attempted.clear()
        next_response = await _dispatch(request, attempt)
        assert attempted[0] == ('cheap' if remembered else 'expensive')
        await next_response.body_iterator.aclose()

    run_async(scenario())


def test_refusal_stream_dispatch_does_not_try_another_model():
    async def scenario():
        request = _request(_rule('ordered'))
        attempted = []

        async def attempt(_request, _client, _providers, _model, _body, rule, _streaming, *_args, **kwargs):
            attempted.append(rule['model'])
            chunks = [_event({'choices': [{'index': 0, 'delta': {'refusal': 'No'}}]}), b'data: [DONE]\n\n']
            response, error = await _stream(chunks)
            return response, error, kwargs.get('attempt_number_start', 1) + 1

        response = await _dispatch(request, attempt)
        body = b''.join([chunk async for chunk in response.body_iterator])
        assert b'refusal' in body
        assert attempted == ['expensive']

    run_async(scenario())


@pytest.mark.parametrize('dialect, reason, success', [
    ('responses', None, True),
    ('anthropic', 'end_turn', True),
    ('anthropic', 'max_tokens', False),
    ('anthropic', 'refusal', False),
])
def test_lkgp_stream_translation_preserves_completion_callback(dialect, reason, success):
    from llm_gateway_core.chat.responses_upstream import responses_stream_to_chat
    from llm_gateway_core.chat.streaming import _anthropic_stream_to_openai

    async def scenario():
        request = _request(_rule('lkgp'), state={'api_key_id': 1})
        if dialect == 'responses':
            chunks = [_event({'type': 'response.output_text.delta', 'delta': 'hello'}),
                      _event({'type': 'response.completed', 'response': {'status': 'completed', 'output': []}})]
        else:
            chunks = [_event({'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': 'hello'}}),
                      _event({'type': 'message_delta', 'delta': {'stop_reason': reason}}),
                      _event({'type': 'message_stop'})]

        async def attempt(_request, _client, _providers, _model, _body, rule, _streaming, *_args, **kwargs):
            response, error = await _stream(chunks)
            if dialect == 'responses':
                response = responses_stream_to_chat(response, rule['model'])
            else:
                response = _anthropic_stream_to_openai(request, response, 'gw')
            return response, error, kwargs.get('attempt_number_start', 1) + 1

        response = await _dispatch(request, attempt)
        async for chunk in response.body_iterator:
            if b'[DONE]' in chunk:
                break
        assert _lkgp_state(request).last_good_target(('user:1', 'gw')) == (('p', 'expensive') if success else None)
        await response.body_iterator.aclose()

    run_async(scenario())


def test_lkgp_remembers_stream_completed_during_attempt_probe():
    async def scenario():
        request = _request(_rule('lkgp'), state={'api_key_id': 1})

        async def attempt(_request, _client, _providers, _model, _body, _rule, _streaming, *_args, **kwargs):
            chunks = [_event({'choices': [{'index': 0, 'delta': {'content': 'hello'}}]}), b'data: [DONE]\n\n']
            response, error = await _stream(chunks)
            buffered = [chunk async for chunk in response.body_iterator]
            async def replay():
                for chunk in buffered:
                    yield chunk
            from llm_gateway_core.services.request_handler import replace_streaming_response_body
            replace_streaming_response_body(response, replay())
            return response, error, kwargs.get('attempt_number_start', 1) + 1

        response = await _dispatch(request, attempt)
        assert _lkgp_state(request).last_good_target(('user:1', 'gw')) == ('p', 'expensive')
        await response.body_iterator.aclose()

    run_async(scenario())


def test_incomplete_responses_terminal_followed_by_done_does_not_count_as_success():
    async def scenario():
        request = _request(_rule('lkgp'), state={'api_key_id': 1})

        async def attempt(_request, _client, _providers, _model, _body, _rule, _streaming, *_args, **kwargs):
            chunks = [_event({'type': 'response.output_text.delta', 'delta': 'hello'}),
                      _event({'type': 'response.incomplete', 'response': {'status': 'incomplete'}}) + b'data: [DONE]\n\n']
            response, error = await _stream(chunks)
            return response, error, kwargs.get('attempt_number_start', 1) + 1

        response = await _dispatch(request, attempt)
        _ = [chunk async for chunk in response.body_iterator]
        assert _lkgp_state(request).last_good_target(('user:1', 'gw')) is None

    run_async(scenario())


@pytest.mark.parametrize('finish_reason', ['stop', 'length', 'content_filter'])
@pytest.mark.parametrize('explicit_done', [True, False])
def test_lkgp_finish_reason_with_explicit_or_synthesized_done(finish_reason, explicit_done):
    async def scenario():
        request = _request(_rule('lkgp'), state={'api_key_id': 1})

        async def attempt(_request, _client, _providers, _model, _body, _rule, _streaming, *_args, **kwargs):
            chunks = [_event({'choices': [{'index': 0, 'delta': {'content': 'hello'}}]}),
                      _event({'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish_reason}]})]
            if explicit_done:
                chunks.append(b'data: [DONE]\n\n')
            response, error = await _stream(chunks)
            return response, error, kwargs.get('attempt_number_start', 1) + 1

        response = await _dispatch(request, attempt)
        body = b''.join([chunk async for chunk in response.body_iterator])
        assert b'[DONE]' in body
        assert _lkgp_state(request).last_good_target(('user:1', 'gw')) == (
            ('p', 'expensive') if finish_reason == 'stop' else None
        )

    run_async(scenario())
