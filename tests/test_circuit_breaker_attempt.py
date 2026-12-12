"""Provider circuit breaker inside one fallback-rule attempt."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

from starlette.requests import Request

from llm_gateway_core.chat import attempt as attempt_module
from llm_gateway_core.config.schemas import CircuitBreakerConfig
from llm_gateway_core.services.error_classifier import classify_error
from llm_gateway_core.services.request_handler import RequestErrorDetail
from llm_gateway_core.services.upstream_routing_state import (
    CircuitBreakerSettings,
    UpstreamQuotaLimits,
    UpstreamRoutingState,
    fingerprint_api_key,
)
from tests._async_compat import run_async

SUCCESS = {
    "id": "chatcmpl-ok",
    "object": "chat.completion",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
}
# open_seconds outlasts the 600s key cooldown a failed call leaves behind, so
# the breaker (not the key cooldown) is what blocks the next request.
OPEN_SECONDS = 3600
BREAKER = CircuitBreakerConfig(failure_threshold=2, window_seconds=86400, open_seconds=OPEN_SECONDS)
SETTINGS = CircuitBreakerSettings.from_config(BREAKER)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Harness:
    """Shared routing state + clock, so several attempts see one breaker."""

    def __init__(self, provider: Any = None, *, stream: bool = False) -> None:
        self.clock = _Clock()
        self.state = UpstreamRoutingState(time_func=self.clock, monotonic_func=self.clock)
        self.provider = provider if provider is not None else _provider(BREAKER)
        self.stream = stream
        self.payloads: list[dict] = []
        self.sleeps: list[float] = []
        self.events: list[dict] = []
        self.requests: list[Request] = []

    def run(
        self,
        outcomes: list[Any],
        *,
        rule: dict | None = None,
        providers_config: dict | None = None,
        attempt_number_start: int = 1,
        budget: int | None = None,
    ) -> tuple:
        request = Request({
            "type": "http", "method": "POST", "path": "/v1/chat/completions",
            "headers": [], "query_string": b"", "state": {},
        })
        self.requests.append(request)
        pending = list(outcomes)
        events_db = Mock()
        events_db.insert_event.side_effect = lambda **kw: self.events.append(kw)

        async def fake_make_llm_request(_client, _url, headers, payload, _stream, **_kw):
            self.payloads.append(dict(payload))
            outcome = pending.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        async def fake_auth(_request, *, provider_name, provider_config, api_key):  # noqa: ARG001
            return SimpleNamespace(headers={"Authorization": f"Bearer {api_key}"}, upstream_key_fingerprint=None)

        sleep = AsyncMock()
        result = run_async(attempt_module.attempt_model_fallback_rule(
            request,
            object(),
            providers_config if providers_config is not None else {"prov": self.provider},
            "gw-model",
            {"model": "gw-model", "messages": [{"role": "user", "content": "hi"}]},
            {"provider": "prov", "model": "m1", "retry_count": 0, **(rule or {})},
            self.stream,
            proxy_http_clients={},
            upstream_routing_state=self.state,
            fallback_events_db=events_db,
            request_id="req-1",
            attempt_number_start=attempt_number_start,
            total_attempts_budget=budget,
            make_llm_request_hook=fake_make_llm_request,
            asyncio_hook=SimpleNamespace(sleep=sleep),
            logging_hook=MagicMock(),
            classify_error_hook=classify_error,
            resolve_provider_auth_material_hook=fake_auth,
        ))
        self.sleeps.extend(c.args[0] for c in sleep.await_args_list)
        return result

    def attempts(self, index: int = -1) -> list[dict]:
        return list(getattr(self.requests[index].state, "llmgateway_fallback_attempts", []))

    def snapshot(self) -> dict | None:
        return self.state.circuit_breaker_snapshot("prov", SETTINGS)

    def trip(self) -> None:
        """Open the breaker through two real failing calls."""
        for _ in range(2):
            self.clock.now += 700  # let the key cooldown of the previous failed call expire
            self.run([(None, _err(500))])
        self.clock.now += 700


def _provider(breaker: CircuitBreakerConfig | None, apikey: str = "KEY-A") -> SimpleNamespace:
    attrs: dict[str, Any] = {"baseUrl": "https://prov.test/v1", "apikey": apikey, "type": "openai", "models": {}}
    if breaker is not None:
        attrs["circuit_breaker"] = breaker
    return SimpleNamespace(**attrs)


def _err(status: int, text: str = "boom") -> RequestErrorDetail:
    return RequestErrorDetail(text, status_code=status)


def test_provider_without_breaker_never_skips() -> None:
    harness = _Harness(_provider(None))
    for _ in range(10):
        harness.run([(None, _err(500))])
        harness.clock.now += 700
    assert len(harness.payloads) == 10
    assert harness.state.circuit_breaker_snapshot("prov", None) is None
    assert all(row["circuit_state"] is None for row in harness.state.get_status_rows())


def test_breaker_opens_after_threshold_and_skips_without_upstream_call() -> None:
    harness = _Harness()
    harness.trip()
    assert len(harness.payloads) == 2
    result = harness.run([])
    assert result[0] is None
    assert result[1].startswith("provider circuit breaker is open (retry in")
    assert len(harness.payloads) == 2


def test_skip_is_recorded_in_event_journal_and_attempt_trail() -> None:
    harness = _Harness()
    harness.trip()
    harness.events.clear()
    harness.run([])
    assert len(harness.events) == 1
    event = harness.events[0]
    assert event["success"] is False and event["error_type"] == "circuit_open" and event["duration_ms"] == 0
    trail = harness.attempts()
    assert [(a["provider"], a["error_class"], a["http_status"]) for a in trail] == [("prov", "circuit_open", None)]


def test_skip_does_not_consume_attempt_number() -> None:
    harness = _Harness()
    harness.trip()
    assert harness.run([], attempt_number_start=3)[2] == 3
    assert harness.events[-1]["attempt_number"] == 3


def test_skip_is_not_counted_as_a_request_in_status_windows() -> None:
    harness = _Harness()
    harness.trip()
    before = sum(row["requests_last_minute"] for row in harness.state.get_status_rows())
    harness.run([])
    assert sum(row["requests_last_minute"] for row in harness.state.get_status_rows()) == before


def test_retries_stop_when_breaker_opens_mid_rule() -> None:
    harness = _Harness()
    result = harness.run(
        [(None, _err(500)), (None, _err(500)), (SUCCESS, None)],
        rule={"retry_count": 3, "retry_delay": 1},
    )
    assert len(harness.payloads) == 2
    # The real upstream error is reported; the skip stays in the event log.
    assert result[0] is None and "provider circuit breaker" not in str(result[1])
    assert "boom" in str(result[1])
    assert harness.events[-1]["error_type"] == "circuit_open"
    # No retry delay is slept once the breaker has opened.
    assert len(harness.sleeps) == 1


def test_half_open_uncounted_probe_failure_still_waits_before_retry() -> None:
    harness = _Harness()
    harness.trip()
    harness.clock.now += OPEN_SECONDS
    result = harness.run([(None, _err(429, "rate limited")), (SUCCESS, None)], rule={"retry_count": 1, "retry_delay": 1})
    # The uncounted probe failure leaves the breaker half-open: the retry may
    # become the next probe, so the retry delay is kept.
    assert result[0] == SUCCESS
    assert len(harness.sleeps) == 1
    assert harness.snapshot()["state"] == "closed"


def test_uncounted_failures_never_open() -> None:
    for status in (429, 401, 403, 400, 404, 422):
        harness = _Harness()
        for _ in range(4):
            harness.run([(None, _err(status, "denied"))])
            harness.clock.now += 100000
        assert harness.snapshot()["state"] == "closed", status
        assert len(harness.payloads) == 4, status


def test_behavior_failure_never_opens() -> None:
    harness = _Harness()
    empty = {"id": "x", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]}
    for _ in range(4):
        harness.run([(empty, None)])
        harness.clock.now += 700
    assert harness.snapshot()["state"] == "closed"


def test_counted_failures_cover_status_codes_and_timeouts() -> None:
    cases = [
        _err(502), _err(503), _err(504), _err(408),
        "ReadTimeout connecting to https://prov.test: slow",
        "RemoteProtocolError connecting to https://prov.test: server disconnected",
    ]
    for failure in cases:
        harness = _Harness()
        for _ in range(2):
            harness.clock.now += 700
            harness.run([(None, failure)])
        assert harness.snapshot()["state"] == "open", failure


def test_half_open_probe_success_closes() -> None:
    harness = _Harness()
    harness.trip()
    harness.clock.now += OPEN_SECONDS
    result = harness.run([(SUCCESS, None)])
    assert result[0] == SUCCESS
    assert harness.snapshot()["state"] == "closed"
    assert harness.run([(SUCCESS, None)])[0] == SUCCESS
    assert len(harness.payloads) == 4


def test_half_open_probe_failure_reopens() -> None:
    harness = _Harness()
    harness.trip()
    harness.clock.now += OPEN_SECONDS
    harness.run([(None, _err(502))])
    snapshot = harness.snapshot()
    assert snapshot["state"] == "open" and snapshot["opened_count"] == 2
    harness.clock.now += 700  # past the key cooldown, still inside the new open period
    result = harness.run([])
    assert result[1].startswith("provider circuit breaker is open")


def test_probe_released_when_upstream_call_is_cancelled() -> None:
    harness = _Harness()
    harness.trip()
    harness.clock.now += OPEN_SECONDS
    try:
        harness.run([asyncio.CancelledError()])
    except BaseException:  # noqa: BLE001 - cancellation propagates by design
        pass
    assert harness.state.circuit_admit("prov", SETTINGS).probe


def test_probe_released_when_quota_blocks_after_admission() -> None:
    provider = _provider(BREAKER)
    provider.upstream_limits = SimpleNamespace(model_dump=lambda: {"rpm": 1})
    harness = _Harness(provider)
    for _ in range(2):
        harness.state.circuit_record("prov", SETTINGS, failed=True, probe=False)
    harness.clock.now += OPEN_SECONDS
    # Use up the shared per-key rpm so the quota refuses the request after the breaker admitted it.
    harness.state.record_attempt_start(
        "prov", "m1", fingerprint_api_key("KEY-A"), key_limits=UpstreamQuotaLimits(rpm=1)
    )
    result = harness.run([])
    assert result[0] is None and "circuit breaker" not in str(result[1])
    assert harness.payloads == []
    assert harness.state.circuit_admit("prov", SETTINGS).probe


def test_probe_released_when_postprocess_raises(monkeypatch) -> None:
    harness = _Harness()
    harness.trip()
    harness.clock.now += OPEN_SECONDS

    async def boom(self, sent, sub_provider):  # noqa: ARG001
        raise RuntimeError("postprocess blew up")

    monkeypatch.setattr(attempt_module.FallbackAttempt, "_postprocess", boom)
    try:
        harness.run([(SUCCESS, None)])
    except RuntimeError:
        pass
    monkeypatch.undo()
    assert harness.state.circuit_admit("prov", SETTINGS).probe


def test_bypass_flag_ignores_breaker_completely() -> None:
    harness = _Harness()
    harness.trip()
    before = harness.snapshot()
    assert harness.run([(SUCCESS, None)], rule={"bypass_circuit_breaker": True})[0] == SUCCESS
    assert harness.snapshot()["state"] == "open"
    harness.clock.now += 700
    harness.run([(None, _err(500))], rule={"bypass_circuit_breaker": True})
    after = harness.snapshot()
    assert after["state"] == "open" and after["opened_count"] == before["opened_count"]
    assert after["recent_failures"] == before["recent_failures"]
    assert len(harness.payloads) == 4


def test_bad_key_in_pool_does_not_open_provider() -> None:
    for status in (401, 429):
        harness = _Harness(_provider(BREAKER, "KEY-A,KEY-B"))
        for _ in range(4):
            harness.run([(None, _err(status, "key rejected")), (SUCCESS, None)])
            harness.clock.now += 100000
        assert harness.snapshot()["state"] == "closed", status
        assert len(harness.payloads) >= 4, status


def test_first_stream_event_5xx_counts() -> None:
    harness = _Harness(stream=True)
    for _ in range(2):
        harness.clock.now += 700
        harness.run([(None, _err(502, "bad gateway"))])
    assert harness.snapshot()["state"] == "open"


def test_breaker_config_read_from_provider_object() -> None:
    harness = _Harness(_provider(None))
    harness.run([(None, _err(500))])
    assert "prov" not in harness.state._circuits
    harness = _Harness(_provider(BREAKER))
    harness.run([(None, _err(500))])
    assert harness.state._circuits["prov"].last_failure == "boom"
