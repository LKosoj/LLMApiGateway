"""Retry policy of ``attempt_model_fallback_rule``: Retry-After threshold,
non-retryable statuses and client-disconnect during the retry sleep."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, Request

from llm_gateway_core.chat.attempt import attempt_model_fallback_rule
from llm_gateway_core.chat.dispatch import _sleep_unless_client_disconnected
from llm_gateway_core.services.request_handler import RequestErrorDetail
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState
from tests._async_compat import run_async

_SUCCESS = {
    "id": "ok",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
}


def _make_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [],
            "query_string": b"",
            "state": {},
        }
    )


async def _fake_auth(*_args, **_kwargs):
    return SimpleNamespace(headers={"Authorization": "Bearer sk-test"}, upstream_key_fingerprint="fp1")


def _run_rule(
    responses: list,
    rule_overrides: dict | None = None,
    *,
    request: Request | None = None,
    body: dict | None = None,
    **kwargs,
):
    calls: list[dict] = []
    pending = iter(responses)

    async def fake_make_llm_request(_client, _url, _headers, payload, _is_streaming, **_kw):
        calls.append(dict(payload))
        return next(pending)

    sleep = AsyncMock()
    rule = {"provider": "openrouter", "model": "m1", "retry_count": 2, "retry_delay": 1}
    rule.update(rule_overrides or {})
    providers_config = {
        "openrouter": SimpleNamespace(
            baseUrl="https://openrouter.test/api/v1", apikey="sk-test", type="openai", models={}
        )
    }

    async def scenario():
        return await attempt_model_fallback_rule(
            request or _make_request(),
            object(),
            providers_config,
            "gw-model",
            body or {"model": "gw-model", "messages": [{"role": "user", "content": "hi"}]},
            rule,
            False,
            proxy_http_clients={},
            upstream_routing_state=UpstreamRoutingState(),
            make_llm_request_hook=fake_make_llm_request,
            asyncio_hook=SimpleNamespace(sleep=sleep),
            logging_hook=MagicMock(),
            classify_error_hook=lambda _e: "client_error",
            resolve_provider_auth_material_hook=_fake_auth,
            **kwargs,
        )

    return scenario, calls, sleep


# 503 rather than 429: a 429 triggers the key switch, covered in
# tests/test_chat_dispatch_key_switch.py.
def test_retry_after_above_threshold_skips_local_retries_without_sleep() -> None:
    scenario, calls, sleep = _run_rule(
        [(None, RequestErrorDetail("overloaded", status_code=503, retry_after=30.0))]
    )
    resp, err, _ = run_async(scenario())
    assert resp is None
    assert err
    assert len(calls) == 1
    sleep.assert_not_awaited()


def test_retry_after_at_threshold_still_waits_and_retries() -> None:
    scenario, calls, sleep = _run_rule(
        [(None, RequestErrorDetail("overloaded", status_code=503, retry_after=10.0)), (_SUCCESS, None)]
    )
    resp, err, _ = run_async(scenario())
    assert err is None
    assert resp is not None
    assert len(calls) == 2
    sleep.assert_awaited_once_with(10.0)


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_non_retryable_status_skips_local_retry(status_code: int) -> None:
    scenario, calls, sleep = _run_rule([(None, RequestErrorDetail("client error", status_code=status_code))])
    resp, err, _ = run_async(scenario())
    assert resp is None
    assert err
    assert len(calls) == 1
    sleep.assert_not_awaited()


def test_server_error_503_is_still_retried_locally() -> None:
    scenario, calls, sleep = _run_rule(
        [(None, RequestErrorDetail("upstream down", status_code=503)), (_SUCCESS, None)]
    )
    resp, err, _ = run_async(scenario())
    assert err is None
    assert resp is not None
    assert len(calls) == 2
    sleep.assert_awaited_once()


def test_forced_tool_choice_downgrade_runs_before_non_retryable_stop() -> None:
    scenario, calls, sleep = _run_rule(
        [
            (None, RequestErrorDetail("tool_choice is not supported by this model", status_code=400)),
            (None, RequestErrorDetail("bad request", status_code=400)),
        ],
        body={
            "model": "gw-model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            "tool_choice": "required",
        },
    )
    resp, err, _ = run_async(scenario())
    assert resp is None
    assert err
    assert len(calls) == 2
    assert calls[1]["tool_choice"] == "auto"
    sleep.assert_not_awaited()


def test_sub_provider_non_retryable_moves_to_next_sub_provider() -> None:
    scenario, calls, _sleep = _run_rule(
        [(None, RequestErrorDetail("No endpoints found", status_code=404)), (_SUCCESS, None)],
        {"providers_order": ["sub1", "sub2"], "use_provider_order_as_fallback": True},
    )
    resp, err, _ = run_async(scenario())
    assert err is None
    assert resp is not None
    assert [call["provider"]["order"] for call in calls] == [["sub1"], ["sub2"]]


def test_sub_providers_all_non_retryable_do_not_resweep() -> None:
    scenario, calls, sleep = _run_rule(
        [
            (None, RequestErrorDetail("No endpoints found", status_code=404)),
            (None, RequestErrorDetail("No endpoints found", status_code=404)),
        ],
        {"providers_order": ["sub1", "sub2"], "use_provider_order_as_fallback": True},
    )
    resp, err, _ = run_async(scenario())
    assert resp is None
    assert err
    assert len(calls) == 2
    sleep.assert_not_awaited()


def test_client_disconnect_during_retry_sleep_stops_chain() -> None:
    request = _make_request()
    request.is_disconnected = AsyncMock(side_effect=[False, True])
    scenario, calls, sleep = _run_rule(
        [(None, RequestErrorDetail("upstream down", status_code=503))],
        {"retry_delay": 2},
        request=request,
        stop_on_client_disconnect=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        run_async(scenario())
    assert exc_info.value.status_code == 499
    assert len(calls) == 1
    sleep.assert_awaited_once_with(0.5)


def test_retry_sleep_ignores_disconnect_without_opt_in() -> None:
    request = _make_request()
    request.is_disconnected = AsyncMock(side_effect=AssertionError("must not poll"))
    scenario, calls, sleep = _run_rule(
        [(None, RequestErrorDetail("upstream down", status_code=503, retry_after=3.0)), (_SUCCESS, None)],
        request=request,
    )
    resp, err, _ = run_async(scenario())
    assert err is None
    assert resp is not None
    assert len(calls) == 2
    sleep.assert_awaited_once_with(3.0)
    request.is_disconnected.assert_not_awaited()


def test_sleep_unless_client_disconnected_slices_and_reports() -> None:
    request = _make_request()
    request.is_disconnected = AsyncMock(return_value=False)
    sleep = AsyncMock()
    assert run_async(_sleep_unless_client_disconnected(request, 1.2, sleep=sleep)) is False
    slept = [call.args[0] for call in sleep.await_args_list]
    assert slept[:2] == [0.5, 0.5]
    assert slept[2] == pytest.approx(0.2)

    request.is_disconnected = AsyncMock(side_effect=[False, True])
    sleep = AsyncMock()
    assert run_async(_sleep_unless_client_disconnected(request, 1.2, sleep=sleep)) is True
    sleep.assert_awaited_once_with(0.5)


def test_sub_provider_retry_skips_non_retryable_and_respects_budget() -> None:
    scenario, calls, _ = _run_rule(
        [(None, RequestErrorDetail("missing", status_code=404)),
         (None, RequestErrorDetail("busy", status_code=503)), (_SUCCESS, None)],
        {"providers_order": ["sub1", "sub2"], "use_provider_order_as_fallback": True, "retry_count": 1},
        total_attempts_budget=3,
    )
    response, error, _ = run_async(scenario())
    assert error is None and response is not None
    assert [call["provider"]["order"] for call in calls] == [["sub1"], ["sub2"], ["sub2"]]


def test_provider_order_without_fallback_keeps_full_order_on_retry() -> None:
    scenario, calls, _ = _run_rule(
        [(None, RequestErrorDetail("busy", status_code=503)), (_SUCCESS, None)],
        {"providers_order": ["sub1", "sub2"], "use_provider_order_as_fallback": False, "retry_count": 1},
        total_attempts_budget=3,
    )
    response, error, _ = run_async(scenario())
    assert error is None and response is not None
    assert [call["provider"]["order"] for call in calls] == [["sub1", "sub2"]] * 2


def test_sub_provider_retry_respects_exhausted_budget() -> None:
    scenario, calls, _ = _run_rule(
        [(None, RequestErrorDetail("missing", status_code=404)),
         (None, RequestErrorDetail("busy", status_code=503))],
        {"providers_order": ["sub1", "sub2"], "use_provider_order_as_fallback": True, "retry_count": 1},
        total_attempts_budget=2,
    )
    response, error, _ = run_async(scenario())
    assert response is None and error
    assert [call["provider"]["order"] for call in calls] == [["sub1"], ["sub2"]]


@pytest.mark.parametrize("delay", [3.0, 30.0])
def test_sub_provider_sweep_keeps_retry_after_from_earlier_failure(delay: float) -> None:
    responses = [
        (None, RequestErrorDetail("busy", status_code=503, retry_after=delay)),
        (None, RequestErrorDetail("failed", status_code=502)),
    ]
    if delay <= 10:
        responses.append((_SUCCESS, None))
    scenario, calls, sleep = _run_rule(
        responses,
        {"providers_order": ["sub1", "sub2"], "use_provider_order_as_fallback": True, "retry_count": 1},
    )
    response, error, _ = run_async(scenario())
    if delay > 10:
        assert response is None and error
        assert len(calls) == 2
        sleep.assert_not_awaited()
    else:
        assert response is not None and error is None
        assert len(calls) == 3
        sleep.assert_awaited_once_with(delay)


@pytest.mark.parametrize(("first", "second", "expected"), [(2.0, 5.0, 5.0), (5.0, 2.0, 5.0), (0.0, 0.0, None)])
def test_sub_provider_sweep_combines_retry_after(first, second, expected):
    scenario, calls, sleep = _run_rule(
        [(None, RequestErrorDetail("first", status_code=503, retry_after=first)),
         (None, RequestErrorDetail("second", status_code=502, retry_after=second)), (_SUCCESS, None)],
        {"providers_order": ["sub1", "sub2"], "use_provider_order_as_fallback": True, "retry_count": 1},
    )
    response, error, _ = run_async(scenario())
    assert response is not None and error is None and len(calls) == 3
    if expected is None:
        assert 0.75 <= sleep.await_args.args[0] <= 1.25
    else:
        sleep.assert_awaited_once_with(expected)
