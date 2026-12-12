import json

import pytest
from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.accounting import ChatStreamDialect
from llm_gateway_core.chat.dialects import _build_openai_usage_to_responses_usage
from llm_gateway_core.chat.responses_upstream import responses_stream_to_chat
from llm_gateway_core.chat.streaming import _DirectChatStreamObservationBuilder, detect_upstream_provider_error_stream
from llm_gateway_core.services.accounting import AccountingValidationError
from llm_gateway_core.services.operation_accounting import build_token_model_component
from llm_gateway_core.services.stream_observation import SSEEvent, SSEFramingError
from llm_gateway_core.utils.usage_tracking import ModelCostRates
from tests._async_compat import run_async


REGISTRY = {("provider", "model"): ModelCostRates(4.0, 10.0, 1.0)}


def test_partial_anthropic_keeps_zero_and_estimates_absent_input():
    for input_value, expected in [(0, 100000), (None, 200000)]:
        builder = _DirectChatStreamObservationBuilder(
            dialect=ChatStreamDialect.ANTHROPIC, provider="provider", model="model",
            cost_rate_registry=REGISTRY, estimated_prompt_tokens=200000,
        )
        usage = {"cache_read_input_tokens": 100000}
        if input_value is not None:
            usage["input_tokens"] = input_value
        builder.observe(SSEEvent(event="message_start", data=json.dumps({
            "type": "message_start", "message": {"usage": usage},
        })))
        assert builder.build_partial().usage.prompt_tokens == expected



@pytest.mark.parametrize("value", [None, "100"])
def test_partial_anthropic_rejects_invalid_cache_count(value):
    builder = _DirectChatStreamObservationBuilder(
        dialect=ChatStreamDialect.ANTHROPIC, provider="provider", model="model",
        cost_rate_registry=REGISTRY, estimated_prompt_tokens=200,
    )
    builder.observe(SSEEvent(event="message_start", data=json.dumps({
        "type": "message_start", "message": {"usage": {"cache_read_input_tokens": value}},
    })))
    with pytest.raises(AccountingValidationError):
        builder.build_partial()

def test_responses_usage_details_cost_and_savings():
    usage = _build_openai_usage_to_responses_usage({
        "prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
        "prompt_tokens_details": {"cached_tokens": 600},
        "completion_tokens_details": {"reasoning_tokens": 30},
        "cost": 0.02, "saved_cost": 0,
    })
    component = build_token_model_component({"usage": usage}, provider="provider", model="model", cost_rate_registry=REGISTRY)
    assert (component.usage.cached_tokens, component.usage.reasoning_tokens) == (600, 30)
    assert component.usage.cost == 0.02
    assert component.usage.cost_saved == 0
    del usage["saved_cost"]
    component = build_token_model_component({"usage": usage}, provider="provider", model="model", cost_rate_registry=REGISTRY)
    assert component.usage.cost_saved == pytest.approx(0.0018)
    usage["saved_cost"] = 0.5
    assert build_token_model_component({"usage": usage}, provider="provider", model="model", cost_rate_registry=REGISTRY).usage.cost_saved == 0.5


def test_stream_parsers_use_configured_event_limit():
    async def run(size, limit):
        async def body():
            yield b'data: ' + json.dumps({"type": "response.output_text.delta", "delta": "x" * size}).encode() + b'\n\n'
        response = StreamingResponse(body())
        converted = responses_stream_to_chat(response, "model", max_event_bytes=limit)
        return [chunk async for chunk in converted.body_iterator]

    assert run_async(run(1_050_046, 2 * 1024 * 1024))
    with pytest.raises(SSEFramingError):
        run_async(run(1_050_046, 1024 * 1024))


def test_provider_error_probe_uses_configured_event_limit():
    async def run():
        async def body():
            yield b'data: ' + json.dumps({"choices": [{"delta": {"content": "x" * 1_050_046}}]}).encode() + b'\n\n'
        return await detect_upstream_provider_error_stream(
            StreamingResponse(body()), "model", is_anthropic_provider=False, max_buffered_bytes=2 * 1024 * 1024,
        )
    _, failure = run_async(run())
    assert failure is None


@pytest.mark.parametrize('upstream_cost', [None, 0.0])
def test_streamed_chat_and_responses_match_usage(upstream_cost):
    chat_usage = {
        'prompt_tokens': 100000, 'completion_tokens': 100, 'total_tokens': 100100,
        'prompt_tokens_details': {'cached_tokens': 80000},
        'completion_tokens_details': {'reasoning_tokens': 90},
        'cost_saved': 0, 'saved_cost': 0.1,
    }
    if upstream_cost is not None:
        chat_usage['cost'] = upstream_cost
    chat = _DirectChatStreamObservationBuilder(
        dialect=ChatStreamDialect.OPENAI, provider='provider', model='model', cost_rate_registry=REGISTRY,
    )
    chat.observe(SSEEvent(data=json.dumps({'usage': chat_usage})))
    chat_result = chat.observe(SSEEvent(data='[DONE]', done=True))
    responses = _DirectChatStreamObservationBuilder(
        dialect=ChatStreamDialect.RESPONSES, provider='provider', model='model', cost_rate_registry=REGISTRY,
    )
    responses_result = responses.observe(SSEEvent(data=json.dumps({
        'type': 'response.completed', 'response': {'usage': _build_openai_usage_to_responses_usage(chat_usage)},
    })))
    for result in (chat_result, responses_result):
        usage = result.usage
        assert (usage.prompt_tokens, usage.cached_tokens, usage.completion_tokens, usage.reasoning_tokens) == (100000, 80000, 100, 90)
        assert usage.cost == pytest.approx(0.161 if upstream_cost is None else 0.0)
        assert usage.cost_saved == 0


def test_responses_stream_default_limit_rejects_large_event():
    async def run():
        async def body():
            yield b'data: ' + json.dumps({'type': 'response.output_text.delta', 'delta': 'x' * 1_050_046}).encode() + b'\n\n'
        converted = responses_stream_to_chat(StreamingResponse(body()), 'model')
        return [chunk async for chunk in converted.body_iterator]
    with pytest.raises(SSEFramingError):
        run_async(run())
