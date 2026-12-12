"""Provider circuit breaker state machine inside ``UpstreamRoutingState``."""
from __future__ import annotations

import threading

from llm_gateway_core.services.upstream_routing_state import (
    CIRCUIT_OPEN_REASON,
    CIRCUIT_PROBE_BUSY_REASON,
    CIRCUIT_PROBE_TIMEOUT_SECONDS,
    CircuitBreakerSettings,
    UpstreamRoutingState,
    is_circuit_open_reason,
)

SETTINGS = CircuitBreakerSettings(failure_threshold=3, window_seconds=60.0, open_seconds=30.0)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _state() -> tuple[UpstreamRoutingState, _Clock]:
    clock = _Clock()
    return UpstreamRoutingState(time_func=clock, monotonic_func=clock), clock


def _fail(state: UpstreamRoutingState, provider: str = "p", settings: CircuitBreakerSettings = SETTINGS) -> None:
    state.circuit_record(provider, settings, failed=True, probe=False, error_detail="boom")


def _open(state: UpstreamRoutingState, provider: str = "p") -> None:
    for _ in range(SETTINGS.failure_threshold):
        _fail(state, provider)


def test_closed_provider_admits_everything() -> None:
    state, _ = _state()
    admission = state.circuit_admit("p", SETTINGS)
    assert admission.allowed and not admission.probe
    assert state.circuit_remaining_seconds("other") is None


def test_threshold_failures_inside_window_open_the_breaker() -> None:
    state, _ = _state()
    for _ in range(SETTINGS.failure_threshold - 1):
        _fail(state)
    assert state.circuit_admit("p", SETTINGS).allowed
    _fail(state)
    admission = state.circuit_admit("p", SETTINGS)
    assert not admission.allowed
    assert admission.reason == f"{CIRCUIT_OPEN_REASON} (retry in 30s)"
    assert is_circuit_open_reason(admission.reason)


def test_failures_outside_window_are_forgotten() -> None:
    state, clock = _state()
    for _ in range(SETTINGS.failure_threshold - 1):
        _fail(state)
    clock.now += SETTINGS.window_seconds + 1
    _fail(state)
    assert state.circuit_admit("p", SETTINGS).allowed


def test_success_does_not_reset_failure_window() -> None:
    state, _ = _state()
    _fail(state)
    state.circuit_record("p", SETTINGS, failed=False, probe=False, success=True)
    _fail(state)
    state.circuit_record("p", SETTINGS, failed=False, probe=False, success=True)
    _fail(state)
    assert not state.circuit_admit("p", SETTINGS).allowed


def test_open_blocks_until_open_seconds_then_allows_single_probe() -> None:
    state, clock = _state()
    _open(state)
    clock.now += SETTINGS.open_seconds - 1
    assert not state.circuit_admit("p", SETTINGS).allowed
    clock.now += 1
    first = state.circuit_admit("p", SETTINGS)
    assert first.allowed and first.probe
    second = state.circuit_admit("p", SETTINGS)
    assert not second.allowed and second.reason == CIRCUIT_PROBE_BUSY_REASON
    assert is_circuit_open_reason(second.reason)


def test_probe_success_closes_and_clears_failures() -> None:
    state, clock = _state()
    _open(state)
    clock.now += SETTINGS.open_seconds
    assert state.circuit_admit("p", SETTINGS).probe
    state.circuit_record("p", SETTINGS, failed=False, probe=True, success=True)
    assert state.circuit_admit("p", SETTINGS).allowed
    for _ in range(SETTINGS.failure_threshold - 1):
        _fail(state)
    assert state.circuit_admit("p", SETTINGS).allowed


def test_probe_counted_failure_reopens_for_full_open_seconds() -> None:
    state, clock = _state()
    _open(state)
    clock.now += SETTINGS.open_seconds
    assert state.circuit_admit("p", SETTINGS).probe
    state.circuit_record("p", SETTINGS, failed=True, probe=True, error_detail="502")
    snapshot = state.circuit_breaker_snapshot("p", SETTINGS)
    assert snapshot["state"] == "open"
    assert snapshot["opened_count"] == 2
    assert snapshot["open_remaining_seconds"] == SETTINGS.open_seconds
    assert not state.circuit_admit("p", SETTINGS).allowed


def test_probe_uncounted_outcome_releases_probe_without_closing() -> None:
    state, clock = _state()
    _open(state)
    clock.now += SETTINGS.open_seconds
    assert state.circuit_admit("p", SETTINGS).probe
    state.circuit_record("p", SETTINGS, failed=False, probe=True, error_detail="429")
    assert state.circuit_breaker_snapshot("p", SETTINGS)["state"] == "half_open"
    assert state.circuit_admit("p", SETTINGS).probe


def test_concurrent_admit_in_half_open_lets_exactly_one_probe_through() -> None:
    state, clock = _state()
    _open(state)
    clock.now += SETTINGS.open_seconds
    barrier = threading.Barrier(16)
    results: list[bool] = []

    def worker() -> None:
        barrier.wait()
        results.append(state.circuit_admit("p", SETTINGS).probe)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count(True) == 1
    assert len(results) == 16


def test_stale_probe_is_taken_over_after_timeout() -> None:
    state, clock = _state()
    _open(state)
    clock.now += SETTINGS.open_seconds
    assert state.circuit_admit("p", SETTINGS).probe
    clock.now += CIRCUIT_PROBE_TIMEOUT_SECONDS - 1
    assert not state.circuit_admit("p", SETTINGS).allowed
    clock.now += 1
    assert state.circuit_admit("p", SETTINGS).probe


def test_release_probe_frees_slot_immediately() -> None:
    state, clock = _state()
    _open(state)
    clock.now += SETTINGS.open_seconds
    assert state.circuit_admit("p", SETTINGS).probe
    state.circuit_release_probe("p")
    state.circuit_release_probe("p")
    assert state.circuit_admit("p", SETTINGS).probe


def test_non_probe_results_are_ignored_while_open_or_half_open() -> None:
    state, clock = _state()
    _open(state)
    state.circuit_record("p", SETTINGS, failed=False, probe=False, success=True)
    _fail(state)
    snapshot = state.circuit_breaker_snapshot("p", SETTINGS)
    assert snapshot["state"] == "open" and snapshot["opened_count"] == 1
    assert snapshot["open_remaining_seconds"] == SETTINGS.open_seconds
    clock.now += SETTINGS.open_seconds
    assert state.circuit_admit("p", SETTINGS).probe
    state.circuit_record("p", SETTINGS, failed=False, probe=False, success=True)
    assert state.circuit_breaker_snapshot("p", SETTINGS)["state"] == "half_open"
    assert not state.circuit_admit("p", SETTINGS).allowed


def test_breakers_are_isolated_per_provider() -> None:
    state, _ = _state()
    _open(state, "a")
    assert not state.circuit_admit("a", SETTINGS).allowed
    assert state.circuit_admit("b", SETTINGS).allowed


def test_threshold_change_applies_on_next_call() -> None:
    state, _ = _state()
    relaxed = CircuitBreakerSettings(failure_threshold=10, window_seconds=60.0, open_seconds=30.0)
    for _ in range(SETTINGS.failure_threshold):
        _fail(state, settings=relaxed)
    assert state.circuit_admit("p", relaxed).allowed


def test_failure_window_stays_bounded() -> None:
    state, clock = _state()
    _open(state)
    assert state.circuit_breaker_snapshot("p", SETTINGS)["recent_failures"] == 0
    wide = CircuitBreakerSettings(failure_threshold=1000, window_seconds=10.0, open_seconds=30.0)
    for _ in range(50):
        clock.now += 1.0
        _fail(state, "q", wide)
    assert len(state._circuits["q"].failures) <= 11


def test_remaining_seconds_helper() -> None:
    state, clock = _state()
    assert state.circuit_remaining_seconds("p") is None
    assert "p" not in state._circuits
    _open(state)
    assert state.circuit_remaining_seconds("p") == SETTINGS.open_seconds
    clock.now += SETTINGS.open_seconds + 5
    assert state.circuit_remaining_seconds("p") == 1.0
    assert state.circuit_admit("p", SETTINGS).probe
    assert state.circuit_remaining_seconds("p") == 1.0
    state.circuit_record("p", SETTINGS, failed=False, probe=True, success=True)
    assert state.circuit_remaining_seconds("p") is None


def test_snapshot_reports_effective_state_without_mutating() -> None:
    state, clock = _state()
    assert state.circuit_breaker_snapshot("p", None) is None
    assert state.circuit_breaker_snapshot("p", SETTINGS)["state"] == "closed"
    _open(state)
    clock.now += SETTINGS.open_seconds
    assert state.circuit_breaker_snapshot("p", SETTINGS)["state"] == "half_open"
    assert state._circuits["p"].state == "open"
    assert state.circuit_admit("p", SETTINGS).probe


def test_status_rows_expose_circuit_fields() -> None:
    state, _ = _state()
    state.record_attempt_start("p", "m", "fp")
    state.record_attempt_start("plain", "m", "fp")
    _open(state)
    rows = {row["provider"]: row for row in state.get_status_rows()}
    assert rows["p"]["circuit_state"] == "open"
    assert rows["p"]["circuit_open_remaining_seconds"] == SETTINGS.open_seconds
    assert rows["p"]["circuit_recent_failures"] == 0
    assert rows["plain"]["circuit_state"] is None


def test_settings_from_config_roundtrip() -> None:
    from llm_gateway_core.config.schemas import CircuitBreakerConfig

    assert CircuitBreakerSettings.from_config(None) is None
    assert CircuitBreakerSettings.from_config(CircuitBreakerConfig()) == CircuitBreakerSettings(5, 60.0, 30.0)
