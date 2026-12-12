"""strategy=fastest/cheapest/lkgp/p2c in dispatch and the latency sample of a successful attempt."""

import logging
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.attempt import FallbackAttempt, attempt_model_fallback_rule
from llm_gateway_core.chat.dispatch import DIRECT_PROVIDER_HEADER, dispatch_chat_request
from llm_gateway_core.chat.model_behavior import ModelBehaviorFailureDetail
from llm_gateway_core.middleware.auth import ROLE_MASTER
from llm_gateway_core.services.request_handler import (
    RequestErrorDetail,
    attach_streaming_response_close_callback,
)
from llm_gateway_core.services.stream_observation import StreamObservationCapacity
from llm_gateway_core.services.upstream_latency_stats import UpstreamLatencyStats
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState
from llm_gateway_core.utils.usage_tracking import build_model_cost_rate_registry
from tests._async_compat import run_async
from tests.runtime_test_support import make_app_services


class _NoExploration(random.Random):
    def random(self) -> float:
        return 0.99


class _SamplePair(random.Random):
    """Always picks the given two chain positions for p2c."""

    def __init__(self, first: int, second: int) -> None:
        super().__init__(0)
        self._pair = [first, second]

    def sample(self, population, k, **_kwargs):
        return list(self._pair)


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


def _dispatch_scripted(
    request, ok_models: set[str], body: dict | None = None, *, overflow_models: set[str] | None = None
) -> tuple[list[str], object]:
    """Dispatch where the attempts of ``ok_models`` succeed and the rest fail.

    Returns the attempted models and the response (``None`` when the chain failed).
    """
    attempted: list[str] = []

    async def attempt(_request, _client, _providers, _model, _body, rule, _streaming, *_args, **kwargs):
        attempted.append(rule["model"])
        number = kwargs.get("attempt_number_start", 1) + 1
        if rule["model"] in ok_models:
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}, None, number
        if rule["model"] in (overflow_models or set()):
            return None, "too many tokens in the prompt", number
        return None, "upstream failed", number

    async def nested_dispatch(*_args, **_kwargs):
        raise AssertionError("not expected")

    try:
        response = run_async(
            dispatch_chat_request(
                request,
                {"model": "gw", "messages": [{"role": "user", "content": "hello"}]} | (body or {}),
                enforce_model_access=False,
                attempt_model_fallback_rule_hook=attempt,
                logging_hook=logging,
                dispatch_chat_request_hook=nested_dispatch,
            )
        )
    except HTTPException:
        response = None
    return attempted, response


def _lkgp_state(request) -> UpstreamRoutingState:
    return request.app.state.services.upstream_routing_state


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


def test_router_forced_start_preserves_tail_despite_dynamic_penalty() -> None:
    rule = _rule("cheapest", dynamic_penalty=True)
    rule["fallback_models"].insert(0, {"provider": "p", "model": "skipped"})
    request = _request(rule, state={
        "llmgateway_forced_fallback_owner_model": "gw",
        "llmgateway_forced_fallback_start_index": 1,
    })
    with patch.object(UpstreamRoutingState, "order_rules_by_penalty", side_effect=lambda rules, _: list(reversed(rules))) as order:
        attempted, _ = _dispatch(request)
    order.assert_not_called()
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


def _run_real_attempt(
    stats: UpstreamLatencyStats, response, *, is_streaming: bool, error=None, rule: dict | None = None
):
    async def fake_make_llm_request(*_args, **_kwargs):
        return response, error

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
            {"provider": "p", "model": "m"} | (rule or {}),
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


def test_lkgp_dispatch_remembers_successful_target_per_api_key() -> None:
    request = _request(_rule("lkgp"), state={"api_key_id": 1})

    first, _ = _dispatch_scripted(request, {"cheap"})
    second, _ = _dispatch_scripted(request, {"cheap"})

    assert first == ["expensive", "cheap"]
    assert second == ["cheap"]


def test_lkgp_memory_is_separate_per_api_key_and_master() -> None:
    request = _request(_rule("lkgp"), state={"api_key_id": 1})
    _dispatch_scripted(request, {"cheap"})

    other_key = _request(_rule("lkgp"), state={"api_key_id": 2})
    other_key.app = request.app
    master = _request(_rule("lkgp"), state={"api_key_id": None, "api_key_role": ROLE_MASTER})
    master.app = request.app

    assert _dispatch_scripted(other_key, {"cheap"})[0] == ["expensive", "cheap"]
    assert _dispatch_scripted(master, {"cheap"})[0] == ["expensive", "cheap"]
    # Every master request is one shared client.
    assert _dispatch_scripted(master, {"cheap"})[0] == ["cheap"]


def test_lkgp_does_not_remember_failed_chain() -> None:
    request = _request(_rule("lkgp"), state={"api_key_id": 1})

    attempted, response = _dispatch_scripted(request, set())

    assert response is None and attempted == ["expensive", "cheap"]
    assert _lkgp_state(request).last_good_target(("user:1", "gw")) is None


def test_lkgp_does_not_remember_context_overflow_fallback_success() -> None:
    rule = _rule("lkgp", context_overflow_fallback={"provider": "p", "model": "big"})
    request = _request(rule, state={"api_key_id": 1})

    attempted, response = _dispatch_scripted(request, {"big"}, overflow_models={"expensive", "cheap"})

    assert response is not None and attempted[-1] == "big"
    assert _lkgp_state(request).last_good_target(("user:1", "gw")) is None


def test_lkgp_does_not_remember_when_finalize_response_raises() -> None:
    request = _request(_rule("lkgp"), state={"api_key_id": 1})

    with patch(
        "llm_gateway_core.chat.dispatch._finalize_chat_success_response",
        side_effect=RuntimeError("boom"),
    ):
        with pytest.raises(RuntimeError):
            run_async(
                dispatch_chat_request(
                    request,
                    {"model": "gw", "messages": [{"role": "user", "content": "hi"}]},
                    enforce_model_access=False,
                    attempt_model_fallback_rule_hook=AsyncMock(
                        return_value=({"choices": []}, None, 2)
                    ),
                    logging_hook=logging,
                    dispatch_chat_request_hook=AsyncMock(),
                )
            )

    assert _lkgp_state(request).last_good_target(("user:1", "gw")) is None


def test_lkgp_router_forced_start_neither_reads_nor_writes_memory() -> None:
    request = _request(
        _rule("lkgp"),
        state={
            "api_key_id": 1,
            "llmgateway_forced_fallback_owner_model": "gw",
            "llmgateway_forced_fallback_start_index": 0,
        },
    )
    _lkgp_state(request).remember_last_good_target(("user:1", "gw"), "p", "cheap")

    attempted, _ = _dispatch_scripted(request, {"expensive"})

    assert attempted == ["expensive"]
    assert _lkgp_state(request).last_good_target(("user:1", "gw")) == ("p", "cheap")


def test_lkgp_direct_provider_request_ignores_strategy_and_memory() -> None:
    request = _request(_rule("lkgp"), state={"api_key_role": ROLE_MASTER})
    request.headers = {DIRECT_PROVIDER_HEADER: "p"}

    attempted, _ = _dispatch_scripted(request, {"expensive"}, {"model": "expensive"})

    assert attempted == ["expensive"]
    state = _lkgp_state(request)
    assert state._last_good_targets == {}


def test_lkgp_memory_key_uses_resolved_routing_model() -> None:
    request = _request(_rule("lkgp"), state={"api_key_id": 1})
    request.state.runtime_snapshot.config_loader.model_rules = {"aliases": {"alias": "gw"}}

    with patch(
        "llm_gateway_core.chat.dispatch.order_by_strategy", side_effect=lambda rules, *_a, **_k: rules
    ) as order:
        _dispatch_scripted(request, {"expensive"}, {"model": "alias"})

    assert order.call_args.kwargs["memory_key"] == ("user:1", "gw")


def test_lkgp_then_dynamic_penalty_keeps_penalized_target_behind() -> None:
    request = _request(_rule("lkgp", dynamic_penalty=True), state={"api_key_id": 1})
    _lkgp_state(request).remember_last_good_target(("user:1", "gw"), "p", "cheap")

    def order_rules_by_penalty(self, rules, providers_config):
        # The remembered target comes first from the strategy; the penalty pushes it back.
        assert [rule["model"] for rule in rules] == ["cheap", "expensive"]
        return list(reversed(rules))

    with patch.object(UpstreamRoutingState, "order_rules_by_penalty", order_rules_by_penalty):
        attempted, _ = _dispatch_scripted(request, set())

    assert attempted == ["expensive", "cheap"]


def _outcome_count(stats: UpstreamLatencyStats) -> int:
    entry = stats._outcomes.get(("p", "m"))
    return entry[1] if entry else 0


def test_successful_attempt_records_success_outcome() -> None:
    stats = UpstreamLatencyStats()
    attempt = _attempt(stats, is_streaming=False)
    for _ in range(3):
        attempt._record_reliability_outcome(True, None)

    assert stats.success_rate("p", "m") == pytest.approx(1.0)


@pytest.mark.parametrize(
    "error",
    [
        RequestErrorDetail("boom", status_code=500),
        RequestErrorDetail("slow down", status_code=429),
        RequestErrorDetail("denied", status_code=401),
        RequestErrorDetail("missing", status_code=404),
        RequestErrorDetail("timeout", status_code=408),
        RequestErrorDetail("Connection error: ConnectError"),
        "Model returned an empty response",
    ],
    ids=["500", "429", "401", "404", "408", "no_status", "behavior"],
)
def test_failed_attempt_records_failure_outcome(error) -> None:
    stats = UpstreamLatencyStats()
    attempt = _attempt(stats, is_streaming=False)
    for _ in range(3):
        attempt._record_reliability_outcome(False, error)

    assert stats.success_rate("p", "m") == pytest.approx(0.0)


@pytest.mark.parametrize(
    "error",
    [
        RequestErrorDetail("bad request", status_code=400),
        RequestErrorDetail("too large", status_code=413),
        RequestErrorDetail("unprocessable", status_code=422),
        RequestErrorDetail("too many tokens in the prompt", status_code=500),
        ModelBehaviorFailureDetail("stream probe buffer exceeded", behavior_class="stream_probe_overflow"),
    ],
    ids=["400", "413", "422", "context_overflow", "stream_probe_overflow"],
)
def test_request_caused_errors_are_not_recorded_as_failures(error) -> None:
    stats = UpstreamLatencyStats()
    attempt = _attempt(stats, is_streaming=False)
    for _ in range(3):
        attempt._record_reliability_outcome(False, error)

    assert _outcome_count(stats) == 0


def test_attempt_without_latency_stats_skips_outcome() -> None:
    attempt = _attempt(None, is_streaming=False)

    # Without latency stats there is nowhere to record: both calls are no-ops.
    assert attempt._record_reliability_outcome(True, None) is None
    assert attempt._record_reliability_outcome(False, RequestErrorDetail("boom", status_code=500)) is None


def test_real_attempt_records_one_outcome_per_try_including_local_retries() -> None:
    stats = UpstreamLatencyStats()

    result, error, _ = _run_real_attempt(
        stats, None, is_streaming=False,
        error=RequestErrorDetail("boom", status_code=500),
        rule={"retry_count": 2, "retry_delay": 1},
    )

    assert result is None and error is not None
    assert _outcome_count(stats) == 3


def test_real_successful_attempt_records_a_single_success_outcome() -> None:
    stats = UpstreamLatencyStats()
    reply = {
        "id": "ok",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 40, "total_tokens": 45},
    }

    result, error, _ = _run_real_attempt(stats, reply, is_streaming=False)

    assert error is None and result is not None
    assert _outcome_count(stats) == 1


def test_p2c_dispatch_orders_by_score_with_injected_rng() -> None:
    stats = UpstreamLatencyStats(rng=_SamplePair(0, 1))
    for _ in range(3):
        stats.record_ms_per_token("p", "expensive", 8000, 40)
        stats.record_ms_per_token("p", "cheap", 2000, 40)

    attempted, _ = _dispatch(_request(_rule("p2c"), stats=stats))

    assert attempted == ["cheap", "expensive"]


def test_p2c_router_forced_start_keeps_config_order() -> None:
    request = _request(
        _rule("p2c"),
        state={
            "llmgateway_forced_fallback_owner_model": "gw",
            "llmgateway_forced_fallback_start_index": 0,
        },
    )

    attempted, _ = _dispatch(request)

    assert attempted == ["expensive", "cheap"]


def test_attempt_blocked_before_send_records_no_outcome() -> None:
    stats = UpstreamLatencyStats()

    with patch.object(UpstreamRoutingState, "record_attempt_start", return_value="upstream key is manually paused"):
        result, error, _ = _run_real_attempt(stats, {"choices": []}, is_streaming=False)

    assert result is None and error is not None
    assert _outcome_count(stats) == 0


def test_least_used_dispatch_uses_routing_state_counts() -> None:
    request = _request(_rule("least-used"))
    state = request.app.state.services.upstream_routing_state
    for _ in range(2):
        state.record_attempt_start("p", "expensive", "k1")

    attempted, _ = _dispatch(request)

    assert attempted == ["cheap", "expensive"]


def test_least_used_router_forced_start_keeps_config_order() -> None:
    request = _request(
        _rule("least-used"),
        state={
            "llmgateway_forced_fallback_owner_model": "gw",
            "llmgateway_forced_fallback_start_index": 0,
        },
    )
    request.app.state.services.upstream_routing_state.record_attempt_start("p", "expensive", "k1")

    attempted, _ = _dispatch(request)

    assert attempted == ["expensive", "cheap"]


def test_least_used_direct_provider_request_ignores_the_strategy() -> None:
    request = _request(_rule("least-used"), state={"api_key_role": ROLE_MASTER})
    request.headers = {DIRECT_PROVIDER_HEADER: "p"}

    with patch("llm_gateway_core.chat.dispatch.order_by_strategy") as order_by_strategy:
        attempted, _ = _dispatch(request, {"model": "expensive"})

    order_by_strategy.assert_not_called()
    assert attempted == ["expensive"]
