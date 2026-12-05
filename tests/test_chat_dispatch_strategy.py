"""strategy=fastest/cheapest in dispatch and the latency sample of a successful attempt."""

import logging
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.attempt import FallbackAttempt, attempt_model_fallback_rule
from llm_gateway_core.chat.dispatch import DIRECT_PROVIDER_HEADER, dispatch_chat_request
from llm_gateway_core.middleware.auth import ROLE_MASTER
from llm_gateway_core.services.request_handler import attach_streaming_response_close_callback
from llm_gateway_core.services.stream_observation import StreamObservationCapacity
from llm_gateway_core.services.upstream_latency_stats import UpstreamLatencyStats
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState
from llm_gateway_core.utils.usage_tracking import build_model_cost_rate_registry
from tests._async_compat import run_async
from tests.runtime_test_support import make_app_services


class _NoExploration(random.Random):
    def random(self) -> float:
        return 0.99


PROVIDERS = {
    "p": SimpleNamespace(
        baseUrl="https://p.example",
        apikey="DIRECT-KEY",
        models={
            "expensive": {"input_rate": 10, "output_rate": 30},
            "cheap": {"input_rate": 0.1, "output_rate": 0.3},
        },
        usage_cost_currency="USD",
        usage_cost_units_per_usd=None,
    )
}


def _rule(strategy: str, **extra) -> dict:
    return {
        "fallback_models": [
            {"provider": "p", "model": "expensive"},
            {"provider": "p", "model": "cheap"},
        ],
        "rotate_models": False,
        "strategy": strategy,
        **extra,
    }


def _request(rule: dict, *, stats: UpstreamLatencyStats | None = None, state: dict | None = None):
    services = make_app_services(
        upstream_latency_stats=stats or UpstreamLatencyStats(rng=_NoExploration()),
    )
    config_loader = SimpleNamespace(
        providers_config=PROVIDERS,
        fallback_rules={"gw": rule},
        model_rules={},
        fusion_rules={},
        router_rules={},
    )
    snapshot = SimpleNamespace(
        config_loader=config_loader,
        cost_rate_registry=build_model_cost_rate_registry(PROVIDERS),
        proxy_http_clients={},
    )
    request_state = SimpleNamespace(runtime_snapshot=snapshot, llmgateway_request_id="req-1", **(state or {}))
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(services=services)),
        state=request_state,
        headers={},
    )


def _dispatch(request, body: dict | None = None) -> tuple[list[str], list[dict]]:
    attempted: list[str] = []
    calls: list[dict] = []

    async def attempt(_request, _client, _providers, _model, _body, rule, _streaming, *_args, **kwargs):
        attempted.append(rule["model"])
        calls.append(kwargs)
        return None, "upstream failed", kwargs.get("attempt_number_start", 1) + 1

    async def nested_dispatch(*_args, **_kwargs):
        raise AssertionError("not expected")

    with pytest.raises(HTTPException):
        run_async(
            dispatch_chat_request(
                request,
                {"model": "gw", "messages": [{"role": "user", "content": "hello " * 50}]} | (body or {}),
                enforce_model_access=False,
                attempt_model_fallback_rule_hook=attempt,
                logging_hook=logging,
                dispatch_chat_request_hook=nested_dispatch,
            )
        )
    return attempted, calls


def test_ordered_strategy_keeps_config_order() -> None:
    attempted, _ = _dispatch(_request(_rule("ordered")))

    assert attempted == ["expensive", "cheap"]


def test_cheapest_strategy_tries_the_cheaper_model_first() -> None:
    attempted, _ = _dispatch(_request(_rule("cheapest")))

    assert attempted == ["cheap", "expensive"]


def test_fastest_strategy_uses_observed_latency() -> None:
    stats = UpstreamLatencyStats(rng=_NoExploration())
    for _ in range(3):
        stats.record_ttft("p", "expensive", 50)
        stats.record_ttft("p", "cheap", 500)

    attempted, _ = _dispatch(_request(_rule("fastest"), stats=stats), {"stream": True})

    assert attempted == ["expensive", "cheap"]


def test_dynamic_penalty_is_applied_on_top_of_the_strategy() -> None:
    seen: list[list[str]] = []

    def order_rules_by_penalty(self, rules, providers_config):
        seen.append([rule["model"] for rule in rules])
        return list(reversed(rules))

    with patch.object(UpstreamRoutingState, "order_rules_by_penalty", order_rules_by_penalty):
        attempted, _ = _dispatch(_request(_rule("cheapest", dynamic_penalty=True)))

    assert seen == [["cheap", "expensive"]]
    assert attempted == ["expensive", "cheap"]


def test_router_forced_start_disables_the_strategy() -> None:
    request = _request(
        _rule("cheapest"),
        state={
            "llmgateway_forced_fallback_owner_model": "gw",
            "llmgateway_forced_fallback_start_index": 0,
        },
    )

    attempted, _ = _dispatch(request)

    assert attempted == ["expensive", "cheap"]


def test_direct_provider_request_ignores_the_strategy() -> None:
    request = _request(_rule("cheapest"), state={"api_key_role": ROLE_MASTER})
    request.headers = {DIRECT_PROVIDER_HEADER: "p"}

    with patch("llm_gateway_core.chat.dispatch.order_by_strategy") as order_by_strategy:
        attempted, _ = _dispatch(request, {"model": "expensive"})

    order_by_strategy.assert_not_called()
    assert attempted == ["expensive"]


def test_cheapest_without_price_at_request_time_returns_500() -> None:
    rule = _rule("cheapest")
    rule["fallback_models"].append({"provider": "p", "model": "unpriced"})

    with pytest.raises(HTTPException) as raised:
        run_async(
            dispatch_chat_request(
                _request(rule),
                {"model": "gw", "messages": [{"role": "user", "content": "hi"}]},
                enforce_model_access=False,
                attempt_model_fallback_rule_hook=None,
                logging_hook=logging,
                dispatch_chat_request_hook=None,
            )
        )

    assert raised.value.status_code == 500
    assert "p/unpriced" in raised.value.detail


def test_dispatch_passes_the_latency_stats_to_every_attempt() -> None:
    request = _request(_rule("ordered"))

    _, calls = _dispatch(request)

    stats = request.app.state.services.upstream_latency_stats
    assert [call["latency_stats"] for call in calls] == [stats, stats]


def _attempt(stats: UpstreamLatencyStats, *, is_streaming: bool) -> FallbackAttempt:
    attempt = FallbackAttempt.__new__(FallbackAttempt)
    attempt._context = SimpleNamespace(
        latency_stats=stats, provider_name="p", provider_model="m", is_streaming=is_streaming
    )
    return attempt


def test_successful_stream_attempt_records_ttft() -> None:
    stats = UpstreamLatencyStats()
    attempt = _attempt(stats, is_streaming=True)
    for _ in range(3):
        attempt._record_latency_sample(SimpleNamespace(llmgateway_ttft_ms=120), 900)

    assert stats.estimate("p", "m", is_streaming=True) == pytest.approx(120.0)
    assert stats.estimate("p", "m", is_streaming=False) is None


def test_successful_non_stream_attempt_records_ms_per_completion_token() -> None:
    stats = UpstreamLatencyStats()
    attempt = _attempt(stats, is_streaming=False)
    for _ in range(3):
        attempt._record_latency_sample({"usage": {"completion_tokens": 40}}, 2000)

    assert stats.estimate("p", "m", is_streaming=False) == pytest.approx(50.0)


def test_non_stream_attempt_without_usage_is_not_measured() -> None:
    stats = UpstreamLatencyStats()
    attempt = _attempt(stats, is_streaming=False)
    for response in ({}, {"usage": {"completion_tokens": 0}}, {"usage": None}, {"usage": {}}):
        for _ in range(3):
            attempt._record_latency_sample(response, 2000)

    assert stats.estimate("p", "m", is_streaming=False) is None


def _run_real_attempt(stats: UpstreamLatencyStats, response, *, is_streaming: bool):
    async def fake_make_llm_request(*_args, **_kwargs):
        return response, None

    async def fake_auth(*_args, **_kwargs):
        return SimpleNamespace(headers={"Authorization": "Bearer sk-test"}, upstream_key_fingerprint="fp1")

    request = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b"", "state": {}})
    providers = {"p": SimpleNamespace(baseUrl="https://p.test/v1", apikey="sk-test", type="openai", models={})}
    return run_async(
        attempt_model_fallback_rule(
            request,
            object(),
            providers,
            "gw",
            {"model": "gw", "messages": [{"role": "user", "content": "hi"}], "stream": is_streaming},
            {"provider": "p", "model": "m"},
            is_streaming,
            proxy_http_clients={},
            upstream_routing_state=UpstreamRoutingState(),
            latency_stats=stats,
            stream_observation_capacity=StreamObservationCapacity(max_items=8, max_bytes=65536),
            stream_event_max_bytes=4096,
            make_llm_request_hook=fake_make_llm_request,
            asyncio_hook=SimpleNamespace(sleep=AsyncMock()),
            logging_hook=MagicMock(),
            classify_error_hook=lambda _e: "client_error",
            resolve_provider_auth_material_hook=fake_auth,
        )
    )


def test_real_non_stream_attempt_updates_the_latency_stats() -> None:
    stats = UpstreamLatencyStats()
    reply = {
        "id": "ok",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 40, "total_tokens": 45},
    }
    for _ in range(3):
        result, error, _ = _run_real_attempt(stats, dict(reply), is_streaming=False)
        assert error is None and result is not None

    assert stats.estimate("p", "m", is_streaming=False) is not None
    assert stats.estimate("p", "m", is_streaming=True) is None


def test_real_stream_attempt_updates_the_latency_stats() -> None:
    stats = UpstreamLatencyStats()

    async def chunks():
        yield b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    for _ in range(3):
        # The real request handler returns an owned stream carrying the TTFT.
        response = attach_streaming_response_close_callback(
            StreamingResponse(chunks(), media_type="text/event-stream"), AsyncMock()
        )
        response.llmgateway_ttft_ms = 120
        result, error, _ = _run_real_attempt(stats, response, is_streaming=True)
        assert error is None and result is not None

    assert stats.estimate("p", "m", is_streaming=True) == pytest.approx(120.0)
    assert stats.estimate("p", "m", is_streaming=False) is None
