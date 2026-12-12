"""Which attempt errors count towards the provider circuit breaker."""
from __future__ import annotations

import pytest

from llm_gateway_core.services.error_classifier import classify_error, is_circuit_breaker_failure
from llm_gateway_core.services.request_handler import RequestErrorDetail
from llm_gateway_core.services.upstream_routing_state import (
    CIRCUIT_OPEN_REASON,
    CIRCUIT_PROBE_BUSY_REASON,
    is_circuit_open_reason,
)


@pytest.mark.parametrize("status", [500, 502, 503, 504, 408])
def test_counted_http_statuses(status: int) -> None:
    assert is_circuit_breaker_failure(RequestErrorDetail("upstream said no", status_code=status))


@pytest.mark.parametrize(
    "name",
    ["ReadTimeout", "ConnectTimeout", "ConnectError", "RemoteProtocolError", "ReadError", "WriteTimeout"],
)
def test_counted_connection_errors(name: str) -> None:
    assert is_circuit_breaker_failure(f"{name} connecting to https://prov.test/v1/chat/completions: boom")


@pytest.mark.parametrize("status", [429, 401, 403, 400, 404, 422, 501, 505])
def test_uncounted_http_statuses(status: int) -> None:
    assert not is_circuit_breaker_failure(RequestErrorDetail("upstream said no", status_code=status))


def test_uncounted_non_availability_signals() -> None:
    behavior = RequestErrorDetail("empty reply", status_code=500)
    behavior.behavior_class = "empty_completion"
    assert not is_circuit_breaker_failure(behavior)
    assert not is_circuit_breaker_failure("maximum context length is 8192 tokens, you requested 9000 tokens")
    assert not is_circuit_breaker_failure("Invalid JSON response from upstream")
    assert not is_circuit_breaker_failure("Unexpected error while reading")
    assert not is_circuit_breaker_failure("PoolTimeout connecting to https://prov.test: pool exhausted")
    assert not is_circuit_breaker_failure(None)
    assert not is_circuit_breaker_failure("")


def test_status_code_wins_over_body_text() -> None:
    assert not is_circuit_breaker_failure(RequestErrorDetail("error 503 in body", status_code=422))
    assert is_circuit_breaker_failure(RequestErrorDetail("Invalid request", status_code=500))


def test_classify_error_labels_circuit_skips() -> None:
    assert classify_error(f"{CIRCUIT_OPEN_REASON} (retry in 12s)") == "circuit_open"
    assert classify_error(CIRCUIT_PROBE_BUSY_REASON) == "circuit_open"
    assert classify_error("something else") == "unknown"
    assert classify_error(RequestErrorDetail("boom", status_code=500)) == "http_500"


def test_is_circuit_open_reason() -> None:
    assert is_circuit_open_reason(CIRCUIT_OPEN_REASON)
    assert is_circuit_open_reason(CIRCUIT_PROBE_BUSY_REASON)
    assert not is_circuit_open_reason("rpm quota exhausted")
    assert not is_circuit_open_reason(None)
