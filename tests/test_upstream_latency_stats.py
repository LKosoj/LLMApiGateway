import random
import sqlite3
from datetime import datetime, timedelta, UTC
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llm_gateway_core.db.fallback_events_db import FallbackEventsDB
from llm_gateway_core.db.tokens_usage_db import TokensUsageDB
from llm_gateway_core.services.upstream_latency_stats import (
    MIN_COMPLETION_TOKENS_FOR_RATE,
    UpstreamLatencyStats,
)
from tests._async_compat import run_async

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


class _FixedRandom(random.Random):
    def __init__(self, value: float, index: int = 0) -> None:
        super().__init__(0)
        self._value = value
        self._index = index

    def random(self) -> float:
        return self._value

    def randrange(self, *_args, **_kwargs) -> int:
        return self._index


def test_ewma_needs_three_samples_and_uses_alpha_0_2() -> None:
    stats = UpstreamLatencyStats()
    stats.record_ttft("p", "m", 100)
    stats.record_ttft("p", "m", 200)
    assert stats.estimate("p", "m", is_streaming=True) is None

    stats.record_ttft("p", "m", 300)

    # 100 -> 0.2*200 + 0.8*100 = 120 -> 0.2*300 + 0.8*120 = 156
    assert stats.estimate("p", "m", is_streaming=True) == pytest.approx(156.0)


def test_stream_and_non_stream_buckets_are_separate() -> None:
    stats = UpstreamLatencyStats()
    for _ in range(3):
        stats.record_ttft("p", "m", 50)
        stats.record_ms_per_token("p", "m", 2000, 100)

    assert stats.estimate("p", "m", is_streaming=True) == pytest.approx(50.0)
    assert stats.estimate("p", "m", is_streaming=False) == pytest.approx(20.0)
    assert stats.estimate("p", "other", is_streaming=True) is None


def test_short_answers_are_not_measured_per_token() -> None:
    stats = UpstreamLatencyStats()
    for _ in range(3):
        stats.record_ms_per_token("p", "m", 1000, MIN_COMPLETION_TOKENS_FOR_RATE - 1)

    assert stats.estimate("p", "m", is_streaming=False) is None


def test_exploration_follows_the_injected_rng() -> None:
    assert UpstreamLatencyStats(rng=_FixedRandom(0.01)).should_explore() is True
    assert UpstreamLatencyStats(rng=_FixedRandom(0.5)).should_explore() is False


def _databases(tmp_path, monkeypatch):
    monkeypatch.setenv("GATEWAY_DB_DIR", str(tmp_path))
    return TokensUsageDB(), FallbackEventsDB()


def _insert_usage(db_path, *, timestamp, provider, model, request_id, ttft_ms=None, completion_tokens=0):
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "INSERT INTO tokens_usage (timestamp, provider, model, request_id, ttft_ms, completion_tokens, operation)"
            " VALUES (?, ?, ?, ?, ?, ?, 'chat')",
            (timestamp.isoformat(), provider, model, request_id, ttft_ms, completion_tokens),
        )


def _insert_attempt(db_path, *, timestamp, provider, model, request_id, duration_ms, success=1):
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "INSERT INTO fallback_events (timestamp, request_id, gateway_model, attempt_number, provider, model,"
            " success, duration_ms, operation) VALUES (?, ?, 'gw', 1, ?, ?, ?, ?, 'chat')",
            (timestamp.isoformat(), request_id, provider, model, success, duration_ms),
        )


def test_warm_up_replays_stream_ttft_and_joined_non_stream_rate(tmp_path, monkeypatch) -> None:
    tokens_db, fallback_db = _databases(tmp_path, monkeypatch)
    recent = NOW - timedelta(hours=1)
    for index in range(3):
        _insert_usage(tokens_db.db_path, timestamp=recent, provider="p", model="stream", request_id=f"s{index}", ttft_ms=90)
        request_id = f"n{index}"
        # A failed earlier attempt of the same request must not be used.
        _insert_attempt(fallback_db.db_path, timestamp=recent, provider="other", model="x", request_id=request_id, duration_ms=9, success=0)
        _insert_attempt(fallback_db.db_path, timestamp=recent, provider="p", model="plain", request_id=request_id, duration_ms=3000)
        _insert_usage(tokens_db.db_path, timestamp=recent, provider="p", model="plain", request_id=request_id, completion_tokens=100)

    stats = UpstreamLatencyStats()
    samples = stats.warm_up(tokens_db.db_path, fallback_db.db_path, now=NOW)

    assert samples == 6
    assert stats.estimate("p", "stream", is_streaming=True) == pytest.approx(90.0)
    assert stats.estimate("p", "plain", is_streaming=False) == pytest.approx(30.0)
    assert stats.estimate("other", "x", is_streaming=False) is None


def test_warm_up_ignores_rows_older_than_24_hours(tmp_path, monkeypatch) -> None:
    tokens_db, fallback_db = _databases(tmp_path, monkeypatch)
    old = NOW - timedelta(hours=25)
    for index in range(3):
        _insert_usage(tokens_db.db_path, timestamp=old, provider="p", model="m", request_id=f"s{index}", ttft_ms=90)

    stats = UpstreamLatencyStats()

    assert stats.warm_up(tokens_db.db_path, fallback_db.db_path, now=NOW) == 0
    assert stats.estimate("p", "m", is_streaming=True) is None


def test_warm_up_skips_an_attempt_that_matches_several_usage_rows(tmp_path, monkeypatch) -> None:
    tokens_db, fallback_db = _databases(tmp_path, monkeypatch)
    recent = NOW - timedelta(hours=1)
    _insert_attempt(fallback_db.db_path, timestamp=recent, provider="p", model="m", request_id="r", duration_ms=3000)
    _insert_usage(tokens_db.db_path, timestamp=recent, provider="p", model="m", request_id="r", completion_tokens=100)
    _insert_usage(tokens_db.db_path, timestamp=recent, provider="p", model="m", request_id="r", completion_tokens=50)

    assert UpstreamLatencyStats().warm_up(tokens_db.db_path, fallback_db.db_path, now=NOW) == 0


def test_startup_warm_up_failure_is_logged_and_leaves_empty_stats(tmp_path) -> None:
    import main

    broken = SimpleNamespace(db_path=tmp_path / "missing-dir" / "tokens_usage.db")

    with patch.object(main.logger, "exception") as log_exception:
        stats = run_async(main._warm_up_upstream_latency_stats(broken, broken))

    assert isinstance(stats, UpstreamLatencyStats)
    assert stats.estimate("p", "m", is_streaming=True) is None
    log_exception.assert_called_once()
    assert "configured order" in log_exception.call_args.args[0]


def test_warm_up_cuts_old_usage_rows_out_of_the_join(tmp_path, monkeypatch) -> None:
    tokens_db, fallback_db = _databases(tmp_path, monkeypatch)
    recent = NOW - timedelta(hours=1)
    for index in range(3):
        _insert_attempt(fallback_db.db_path, timestamp=recent, provider="p", model="m", request_id=f"r{index}", duration_ms=3000)
        # Beyond the 24h window plus the join margin: must not be scanned or joined.
        _insert_usage(tokens_db.db_path, timestamp=NOW - timedelta(hours=26), provider="p", model="m", request_id=f"r{index}", completion_tokens=100)

    stats = UpstreamLatencyStats()

    assert stats.warm_up(tokens_db.db_path, fallback_db.db_path, now=NOW) == 0
    assert stats.estimate("p", "m", is_streaming=False) is None


def test_warm_up_join_restricts_usage_rows_by_timestamp(tmp_path, monkeypatch) -> None:
    tokens_db, fallback_db = _databases(tmp_path, monkeypatch)
    statements: list[str] = []
    real_connect = sqlite3.connect

    def tracing_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    with patch("llm_gateway_core.services.upstream_latency_stats.sqlite3.connect", tracing_connect):
        UpstreamLatencyStats().warm_up(tokens_db.db_path, fallback_db.db_path, now=NOW)

    stream_query, join_query = (s for s in statements if "FROM tokens_usage" in s or "JOIN tokens_usage" in s)
    assert "WHERE timestamp >= '2026-12-04T12:00:00+00:00'" in stream_query
    assert "fe.timestamp >= '2026-12-04T12:00:00+00:00'" in join_query
    assert "tu.timestamp >= '2026-12-04T11:00:00+00:00'" in join_query


def test_warm_up_skips_a_stream_whose_rejected_component_shares_the_pair(tmp_path, monkeypatch) -> None:
    tokens_db, fallback_db = _databases(tmp_path, monkeypatch)
    recent = NOW - timedelta(hours=1)
    for index in range(3):
        request_id = f"s{index}"
        _insert_attempt(fallback_db.db_path, timestamp=recent, provider="p", model="m", request_id=request_id, duration_ms=3000)
        # The successful stream row and a rejected component without TTFT.
        _insert_usage(tokens_db.db_path, timestamp=recent, provider="p", model="m", request_id=request_id, ttft_ms=80, completion_tokens=100)
        _insert_usage(tokens_db.db_path, timestamp=recent, provider="p", model="m", request_id=request_id, completion_tokens=100)

    stats = UpstreamLatencyStats()
    stats.warm_up(tokens_db.db_path, fallback_db.db_path, now=NOW)

    assert stats.estimate("p", "m", is_streaming=True) == pytest.approx(80.0)
    assert stats.estimate("p", "m", is_streaming=False) is None
