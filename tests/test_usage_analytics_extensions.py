"""Focused tests for the analytics extensions.

Covers the write path (client metadata on usage rows, durable hourly/lifetime
aggregates), the dashboard read path (throughput, pin-honored counters,
per-provider latency, hourly-backed series, lifetime totals) and the
request-extraction helpers feeding the chat commit site.
"""
from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import datetime, UTC
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_gateway_core.db.tokens_usage_db import TokensUsageDB
from llm_gateway_core.services.accounting import (
    ACCOUNTING_EVENT_VERSION,
    AccountingError,
    AccountingEvent,
    AccountingEventKind,
    AccountingUsage,
    BillingComponent,
    build_component_sum_usage,
    CostSource,
    SourceStatus,
)
from llm_gateway_core.utils.usage_tracking import (
    MAX_CLIENT_USER_AGENT_CHARS,
    extract_request_client_ip,
    extract_request_fallback_depth,
    extract_request_user_agent,
    extract_request_x_title,
)
from tests._async_compat import run_async


@pytest.fixture
def source_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TokensUsageDB:
    monkeypatch.setenv("GATEWAY_DB_DIR", str(tmp_path))
    return TokensUsageDB(db_filename="analytics-extensions.db")


def _usage(
    *,
    prompt_tokens: int = 30,
    completion_tokens: int = 20,
    cost: float = 0.25,
    cost_saved: float = 0.05,
    duration_ms: int | None = 125,
    ttft_ms: int | None = None,
) -> AccountingUsage:
    return AccountingUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost=cost,
        cost_saved=cost_saved,
        duration_ms=duration_ms,
        ttft_ms=ttft_ms,
    )


def _charge(
    event_id: str,
    *,
    usage: AccountingUsage | None = None,
    occurred_at: datetime | None = None,
    provider: str = "provider-a",
    client_ip: str | None = None,
    client_user_agent: str | None = None,
    fallback_depth: int | None = None,
) -> AccountingEvent:
    return AccountingEvent(
        version=ACCOUNTING_EVENT_VERSION,
        event_id=event_id,
        kind=AccountingEventKind.CHARGE,
        api_key_id=7,
        method="POST",
        route_template="/v1/chat/completions",
        operation="chat",
        gateway_model="gateway/chat",
        provider=provider,
        model="model-a",
        usage=usage or _usage(),
        cost_source=CostSource.UPSTREAM,
        occurred_at=occurred_at or datetime(2026, 7, 13, 10, 0, tzinfo=UTC),
        client_ip=client_ip,
        client_user_agent=client_user_agent,
        fallback_depth=fallback_depth,
    )


def _dashboard(db: TokensUsageDB, **kwargs) -> dict:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    end = datetime(2100, 1, 1, tzinfo=UTC)
    return run_async(db.get_dashboard_usage("day", start, end, **kwargs))


def _usage_row(db: TokensUsageDB, event_id: str) -> sqlite3.Row:
    with sqlite3.connect(db.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(
            "SELECT * FROM tokens_usage WHERE accounting_event_id = ?",
            (event_id,),
        ).fetchone()


def _single_row(db: TokensUsageDB, sql: str) -> sqlite3.Row | None:
    with sqlite3.connect(db.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql).fetchone()


# ── client metadata on usage rows ────────────────────────────────────────────


def test_accept_event_persists_client_metadata(source_db: TokensUsageDB) -> None:
    event = _charge(
        "evt-meta-1",
        client_ip="203.0.113.7",
        client_user_agent="python-requests/2.32.3",
        fallback_depth=2,
    )
    acceptance = source_db.accept_accounting_event(event)
    assert acceptance.status is SourceStatus.ACCEPTED

    row = _usage_row(source_db, "evt-meta-1")
    assert row["client_ip"] == "203.0.113.7"
    assert row["client_user_agent"] == "python-requests/2.32.3"
    assert row["fallback_depth"] == 2


def test_client_metadata_defaults_to_null(source_db: TokensUsageDB) -> None:
    source_db.accept_accounting_event(_charge("evt-meta-2"))
    row = _usage_row(source_db, "evt-meta-2")
    assert row["client_ip"] is None
    assert row["client_user_agent"] is None
    assert row["fallback_depth"] is None


def test_client_metadata_is_outside_billing_fingerprint(
    source_db: TokensUsageDB,
) -> None:
    base = _charge("evt-meta-3")
    enriched = replace(
        base,
        client_ip="198.51.100.9",
        client_user_agent="curl/8.6.0",
        fallback_depth=1,
    )
    assert base.billing_fingerprint == enriched.billing_fingerprint

    assert source_db.accept_accounting_event(enriched).status is SourceStatus.ACCEPTED
    # A re-delivery without the metadata still deduplicates as the same event.
    assert source_db.accept_accounting_event(base).status is SourceStatus.DUPLICATE
    with sqlite3.connect(source_db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tokens_usage").fetchone()[0] == 1


def test_negative_fallback_depth_is_rejected() -> None:
    with pytest.raises(AccountingError):
        _charge("evt-meta-4", fallback_depth=-1)


# ── durable hourly/lifetime aggregates ───────────────────────────────────────


def test_accepted_events_fold_into_hourly_and_lifetime(
    source_db: TokensUsageDB,
) -> None:
    first = _charge(
        "evt-agg-1",
        usage=_usage(prompt_tokens=10, completion_tokens=5, cost=0.1, cost_saved=0.2, duration_ms=100),
        occurred_at=datetime(2026, 7, 13, 10, 15, tzinfo=UTC),
    )
    same_hour = _charge(
        "evt-agg-2",
        usage=_usage(prompt_tokens=1, completion_tokens=2, cost=0.3, cost_saved=0.0, duration_ms=None),
        occurred_at=datetime(2026, 7, 13, 10, 45, tzinfo=UTC),
    )
    other_hour = _charge(
        "evt-agg-3",
        usage=_usage(prompt_tokens=7, completion_tokens=3, cost=0.05, cost_saved=0.5, duration_ms=40),
        occurred_at=datetime(2026, 7, 13, 11, 5, tzinfo=UTC),
    )
    for event in (first, same_hour, other_hour):
        assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED

    with sqlite3.connect(source_db.db_path) as conn:
        conn.row_factory = sqlite3.Row
        hourly = {
            row["hour"]: row
            for row in conn.execute("SELECT * FROM usage_hourly ORDER BY hour")
        }
    assert set(hourly) == {"2026-07-13T10:00:00", "2026-07-13T11:00:00"}
    ten = hourly["2026-07-13T10:00:00"]
    assert ten["requests"] == 2
    assert ten["prompt_tokens"] == 11
    assert ten["completion_tokens"] == 7
    assert ten["total_tokens"] == 18
    assert ten["cost"] == pytest.approx(0.4)
    assert ten["cost_saved"] == pytest.approx(0.2)
    assert ten["duration_ms_sum"] == 100
    assert ten["duration_count"] == 1

    lifetime = _single_row(source_db, "SELECT * FROM usage_lifetime")
    assert lifetime["requests"] == 3
    assert lifetime["total_tokens"] == 15 + 3 + 10
    assert lifetime["cost"] == pytest.approx(0.45)
    assert lifetime["cost_saved"] == pytest.approx(0.7)
    assert lifetime["first_event_at"] == "2026-07-13T10:15:00+00:00"


def test_duplicate_event_does_not_double_aggregates(
    source_db: TokensUsageDB,
) -> None:
    event = _charge("evt-agg-dup")
    assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED
    assert source_db.accept_accounting_event(event).status is SourceStatus.DUPLICATE

    lifetime = _single_row(source_db, "SELECT * FROM usage_lifetime")
    assert lifetime["requests"] == 1
    hourly = _single_row(source_db, "SELECT * FROM usage_hourly")
    assert hourly["requests"] == 1


def test_cleanup_old_records_preserves_aggregates(
    source_db: TokensUsageDB,
) -> None:
    stale = _charge(
        "evt-agg-old",
        occurred_at=datetime(2020, 1, 1, 0, 0, tzinfo=UTC),
    )
    assert source_db.accept_accounting_event(stale).status is SourceStatus.ACCEPTED
    # Retention is pending-safe: only projected rows are prunable.
    source_db.mark_accounting_event_projected(
        stale.event_id,
        stale.billing_fingerprint,
        datetime(2020, 1, 1, 0, 5, tzinfo=UTC),
    )

    source_db.cleanup_old_records(retention_days=180)

    with sqlite3.connect(source_db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM tokens_usage").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM usage_hourly").fetchone()[0] == 1
        assert conn.execute("SELECT requests FROM usage_lifetime").fetchone()[0] == 1


# ── dashboard read path ──────────────────────────────────────────────────────


def test_dashboard_summary_reports_throughput_and_pin_honored(
    source_db: TokensUsageDB,
) -> None:
    pinned = _charge(
        "evt-read-1",
        usage=_usage(completion_tokens=20, duration_ms=1000),
        fallback_depth=0,
    )
    degraded = _charge(
        "evt-read-2",
        usage=_usage(completion_tokens=30, duration_ms=500),
        fallback_depth=2,
    )
    untracked = _charge("evt-read-3", usage=_usage(duration_ms=None))
    for event in (pinned, degraded, untracked):
        assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED

    summary = _dashboard(source_db)["summary"]
    assert summary["requests"] == 3
    assert summary["tokens_per_second"] == pytest.approx((20 + 30) * 1000 / 1500)
    assert summary["first_attempt_requests"] == 1
    assert summary["fallback_tracked_requests"] == 2


def test_dashboard_providers_breakdown_reports_latency_and_throughput(
    source_db: TokensUsageDB,
) -> None:
    for index, (duration, ttft) in enumerate([(100, 50), (200, 60), (300, 70)]):
        event = _charge(
            f"evt-prov-a-{index}",
            usage=_usage(completion_tokens=20, duration_ms=duration, ttft_ms=ttft),
        )
        assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED
    other = _charge(
        "evt-prov-b",
        provider="provider-b",
        usage=_usage(duration_ms=400, ttft_ms=None),
    )
    assert source_db.accept_accounting_event(other).status is SourceStatus.ACCEPTED

    providers = {
        row["label"]: row for row in _dashboard(source_db)["breakdowns"]["providers"]
    }
    assert providers["provider-a"]["ttft_avg_ms"] == 60
    assert providers["provider-a"]["duration_p95_ms"] == 300
    assert providers["provider-a"]["tokens_per_second"] == pytest.approx(100.0)
    assert providers["provider-b"]["ttft_avg_ms"] is None
    assert providers["provider-b"]["duration_p95_ms"] == 400


def test_dashboard_unfiltered_series_survives_raw_pruning(
    source_db: TokensUsageDB,
) -> None:
    early = _charge(
        "evt-series-1", occurred_at=datetime(2026, 7, 10, 8, 0, tzinfo=UTC)
    )
    late = _charge(
        "evt-series-2", occurred_at=datetime(2026, 7, 12, 9, 30, tzinfo=UTC)
    )
    for event in (early, late):
        assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED
    # Simulate the retention loop having pruned every raw row.
    with sqlite3.connect(source_db.db_path) as conn:
        conn.execute("DELETE FROM tokens_usage")

    series = _dashboard(source_db)["series"]
    assert [(row["time_period"], row["requests"]) for row in series] == [
        ("2026-07-10", 1),
        ("2026-07-12", 1),
    ]
    # Filtered views still read raw rows only.
    assert _dashboard(source_db, provider="provider-a")["series"] == []


def test_dashboard_recent_records_include_client_metadata(
    source_db: TokensUsageDB,
) -> None:
    event = _charge(
        "evt-recent-1",
        client_ip="203.0.113.7",
        client_user_agent="curl/8.6.0",
        fallback_depth=1,
    )
    assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED

    record = _dashboard(source_db)["recent_records"][0]
    assert record["client_ip"] == "203.0.113.7"
    assert record["client_user_agent"] == "curl/8.6.0"
    assert record["fallback_depth"] == 1


def test_get_lifetime_totals_returns_counters(source_db: TokensUsageDB) -> None:
    assert run_async(source_db.get_lifetime_totals()) is None

    event = _charge(
        "evt-life-1",
        usage=_usage(prompt_tokens=10, completion_tokens=5, cost=0.1, cost_saved=0.2),
        occurred_at=datetime(2026, 7, 13, 10, 15, tzinfo=UTC),
    )
    assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED

    totals = run_async(source_db.get_lifetime_totals())
    assert totals == {
        "requests": 1,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "cost": pytest.approx(0.1),
        "cost_saved": pytest.approx(0.2),
        "first_event_at": "2026-07-13T10:15:00+00:00",
    }


def test_init_backfills_aggregates_from_existing_rows(
    source_db: TokensUsageDB,
) -> None:
    first = _charge(
        "evt-backfill-1", occurred_at=datetime(2026, 7, 13, 10, 15, tzinfo=UTC)
    )
    second = _charge(
        "evt-backfill-2", occurred_at=datetime(2026, 7, 13, 11, 5, tzinfo=UTC)
    )
    for event in (first, second):
        assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED
    # Simulate a pre-aggregates database: raw rows exist, aggregates do not.
    with sqlite3.connect(source_db.db_path) as conn:
        conn.execute("DELETE FROM usage_hourly")
        conn.execute("DELETE FROM usage_lifetime")

    reopened = TokensUsageDB(db_filename="analytics-extensions.db")

    with sqlite3.connect(reopened.db_path) as conn:
        hours = [row[0] for row in conn.execute("SELECT hour FROM usage_hourly ORDER BY hour")]
    assert hours == ["2026-07-13T10:00:00", "2026-07-13T11:00:00"]
    totals = run_async(reopened.get_lifetime_totals())
    assert totals is not None
    assert totals["requests"] == 2
    assert totals["first_event_at"] == "2026-07-13T10:15:00+00:00"


# ── request extraction helpers ───────────────────────────────────────────────


def _fake_request(
    *,
    host: str | None = "127.0.0.1",
    headers: dict[str, str] | None = None,
    state: SimpleNamespace | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        client=SimpleNamespace(host=host) if host is not None else None,
        headers=headers or {},
        state=state or SimpleNamespace(),
    )


@pytest.mark.parametrize(('headers', 'expected'), [
    ({'x-title': ' App ', 'originator': 'codex-tui', 'user-agent': 'curl/8'}, 'App'),
    ({'x-title': ' ', 'originator': ' codex-tui ', 'user-agent': 'curl/8'}, 'codex-tui'),
    ({'originator': 'codex-tui', 'user-agent': 'curl/8'}, 'codex-tui'),
    ({'originator': ' ', 'user-agent': ' curl/8 '}, 'curl/8'),
    ({'user-agent': 'curl/8'}, 'curl/8'),
    ({'user-agent': 'x' * 1000}, 'x' * MAX_CLIENT_USER_AGENT_CHARS),
    ({'x-title': ' ', 'originator': ' ', 'user-agent': ' '}, None),
    ({}, None),
])
def test_request_title_header_priority(headers, expected) -> None:
    assert extract_request_x_title(_fake_request(headers=headers)) == expected
    assert extract_request_x_title(None) is None


def test_extract_request_client_ip_returns_peer_host() -> None:
    assert extract_request_client_ip(_fake_request(host="203.0.113.7")) == "203.0.113.7"
    assert extract_request_client_ip(_fake_request(host=None)) is None
    assert extract_request_client_ip(None) is None


def test_extract_request_user_agent_is_trimmed_and_bounded() -> None:
    assert (
        extract_request_user_agent(_fake_request(headers={"user-agent": "  curl/8.6.0  "}))
        == "curl/8.6.0"
    )
    oversized = "x" * (MAX_CLIENT_USER_AGENT_CHARS + 50)
    extracted = extract_request_user_agent(_fake_request(headers={"user-agent": oversized}))
    assert extracted == "x" * MAX_CLIENT_USER_AGENT_CHARS
    assert extract_request_user_agent(_fake_request(headers={})) is None
    assert extract_request_user_agent(None) is None


def test_extract_request_fallback_depth_counts_failed_attempts() -> None:
    trail = [
        {"provider": "a", "model": "m", "error_class": "rate_limit"},
        {"provider": "b", "model": "m", "error_class": "server_error"},
        {"provider": "c", "model": "m", "error_class": None},
    ]
    request = _fake_request(state=SimpleNamespace(llmgateway_fallback_attempts=trail))
    assert extract_request_fallback_depth(request) == 2

    clean = _fake_request(
        state=SimpleNamespace(
            llmgateway_fallback_attempts=[{"provider": "a", "model": "m", "error_class": None}]
        )
    )
    assert extract_request_fallback_depth(clean) == 0
    assert extract_request_fallback_depth(_fake_request()) is None
    assert extract_request_fallback_depth(None) is None


# ── requests to models without a price ───────────────────────────────────────


def test_dashboard_counts_cost_unavailable_requests_and_top_models(
    source_db: TokensUsageDB,
) -> None:
    unpriced = replace(_usage(cost=0.0), cost_unavailable=True)
    events = [
        replace(_charge("evt-nocost-1", usage=unpriced), model="model-x"),
        replace(_charge("evt-nocost-2", usage=unpriced), model="model-x"),
        replace(_charge("evt-nocost-3", usage=unpriced, provider="provider-b"), model="model-y"),
        _charge("evt-priced"),
    ]
    for event in events:
        assert source_db.accept_accounting_event(event).status is SourceStatus.ACCEPTED

    summary = _dashboard(source_db)["summary"]
    assert summary["cost_unavailable_requests"] == 3
    assert summary["cost_unavailable_models"] == [
        {"provider": "provider-a", "model": "model-x", "requests": 2},
        {"provider": "provider-b", "model": "model-y", "requests": 1},
    ]
    # Cost accounting itself is untouched by the counter.
    assert summary["cost"] == pytest.approx(0.25)
    # The count follows the same filters as the rest of the dashboard.
    filtered = _dashboard(source_db, provider="provider-b")["summary"]
    assert filtered["cost_unavailable_requests"] == 1


def test_dashboard_cost_unavailable_is_zero_when_all_models_priced(
    source_db: TokensUsageDB,
) -> None:
    assert source_db.accept_accounting_event(_charge("evt-ok")).status is SourceStatus.ACCEPTED
    summary = _dashboard(source_db)["summary"]
    assert summary["cost_unavailable_requests"] == 0
    assert summary["cost_unavailable_models"] == []


def test_dashboard_provider_costs_use_components_without_extra_requests(source_db):
    components = (
        BillingComponent("provider-a", "model-a", _usage(cost=0.1), CostSource.UPSTREAM),
        BillingComponent("provider-b", "model-b", _usage(cost=0.2), CostSource.TOKEN_REGISTRY),
        BillingComponent("provider-b", "model-b", _usage(cost=0.3), CostSource.UPSTREAM),
    )
    event = replace(_charge("fusion"), components=components,
                    usage=build_component_sum_usage(components), cost_source=CostSource.COMPONENT_SUM)
    source_db.accept_accounting_event(event)
    source_db.accept_accounting_event(_charge("ordinary", usage=_usage(cost=0.4)))
    result = _dashboard(source_db)
    assert result["summary"]["requests"] == 2
    costs = {row["label"]: row["cost"] for row in result["breakdowns"]["provider_costs"]}
    assert costs == pytest.approx({"provider-a": 0.5, "provider-b": 0.5})
    filtered = _dashboard(source_db, provider="provider-a")
    assert len(filtered["breakdowns"]["provider_costs"]) == 2


def test_dashboard_series_respects_partial_hour_boundaries(source_db):
    for minute in (5, 15, 25, 35, 45, 55):
        source_db.accept_accounting_event(_charge(str(minute), occurred_at=datetime(2026, 7, 13, 10, minute, tzinfo=UTC)))
    start = datetime(2026, 7, 13, 10, 15, tzinfo=UTC)
    end = datetime(2026, 7, 13, 10, 45, tzinfo=UTC)
    result = run_async(source_db.get_dashboard_usage("hour", start, end))
    assert result["summary"]["requests"] == 4
    assert result["series"][0]["requests"] == 4
    filtered = run_async(source_db.get_dashboard_usage("hour", start, end, provider="provider-a"))
    assert filtered["series"][0]["requests"] == 4


def test_dashboard_cost_source_distinguishes_components_and_unknown(source_db):
    source_db.accept_accounting_event(_charge("upstream"))
    source_db.accept_accounting_event(replace(_charge("registry"), cost_source=CostSource.TOKEN_REGISTRY))
    components = (
        BillingComponent("a", "a", _usage(cost=0.1), CostSource.UPSTREAM),
        BillingComponent("b", "b", _usage(cost=0.2), CostSource.TOKEN_REGISTRY),
    )
    source_db.accept_accounting_event(replace(
        _charge("mixed"), components=components,
        usage=build_component_sum_usage(components), cost_source=CostSource.COMPONENT_SUM,
    ))
    for source in ("upstream", "token_registry", "mixed"):
        assert _dashboard(source_db, cost_source=source)["summary"]["requests"] == 1
    with sqlite3.connect(source_db.db_path) as conn:
        conn.execute("DELETE FROM accounting_event_components WHERE event_id = 'mixed'")
        conn.execute("DELETE FROM accounting_outbox WHERE event_id = 'mixed'")
    assert _dashboard(source_db, cost_source="unknown")["summary"]["requests"] == 1


def test_dashboard_partial_pruned_hour_preserves_hourly_total(source_db):
    for minute in (10, 20, 40):
        source_db.accept_accounting_event(_charge(str(minute), occurred_at=datetime(2026, 7, 13, 10, minute, tzinfo=UTC)))
    with sqlite3.connect(source_db.db_path) as conn:
        conn.execute("DELETE FROM tokens_usage WHERE accounting_event_id = '10'")
    start = datetime(2026, 7, 13, 10, 15, tzinfo=UTC)
    end = datetime(2026, 7, 13, 10, 45, tzinfo=UTC)
    result = run_async(source_db.get_dashboard_usage("hour", start, end))
    assert result["series"][0]["requests"] == 3


def test_unavailable_cost_source_is_unknown_even_when_components_exist(source_db):
    component = BillingComponent("a", "a", replace(_usage(cost=0), cost_unavailable=True), CostSource.OPERATION_DEFAULT)
    event = replace(_charge("unavailable"), components=(component,),
                    usage=build_component_sum_usage((component,)),
                    cost_source=CostSource.COMPONENT_SUM)
    source_db.accept_accounting_event(event)
    source_db.accept_accounting_event(replace(
        _charge("unavailable-single"), usage=replace(_usage(cost=0), cost_unavailable=True),
        cost_source=CostSource.OPERATION_DEFAULT,
    ))
    assert _dashboard(source_db, cost_source="unknown")["summary"]["requests"] == 2
    assert _dashboard(source_db, cost_source="other")["summary"]["requests"] == 0


def test_cleanup_preserves_partial_hour_and_fusion_costs(source_db):
    components = (
        BillingComponent("provider-a", "a", _usage(cost=0.1), CostSource.UPSTREAM),
        BillingComponent("provider-b", "b", _usage(cost=0.2), CostSource.UPSTREAM),
    )
    for minute in (5, 15, 25):
        event = replace(
            _charge(str(minute), occurred_at=datetime(2020, 1, 1, 10, minute, tzinfo=UTC)),
            components=components, usage=build_component_sum_usage(components),
            cost_source=CostSource.COMPONENT_SUM,
        )
        source_db.accept_accounting_event(event)
        source_db.mark_accounting_event_projected(event.event_id, event.billing_fingerprint,
                                                  datetime(2020, 1, 2, tzinfo=UTC))
    start = datetime(2020, 1, 1, 10, 10, tzinfo=UTC)
    end = datetime(2020, 1, 1, 10, 20, tzinfo=UTC)
    before = run_async(source_db.get_dashboard_usage("hour", start, end))
    source_db.cleanup_old_records(retention_days=180)
    source_db.cleanup_old_records(retention_days=180)
    with sqlite3.connect(source_db.db_path) as conn:
        conn.execute("UPDATE accounting_outbox SET created_at = '2020-01-02T00:00:00+00:00'")
    assert source_db.cleanup_accounting_records(cutoff=datetime(2021, 1, 1, tzinfo=UTC)) == 3
    after = run_async(source_db.get_dashboard_usage("hour", start, end))
    assert after["series"] == before["series"]
    assert after["breakdowns"]["provider_costs"] == before["breakdowns"]["provider_costs"]
    for key in ("requests", "prompt_tokens", "completion_tokens", "total_tokens", "cost", "cost_saved"):
        assert after["summary"][key] == pytest.approx(before["summary"][key])
    assert after["summary"]["retained_requests"] == 1
    assert after["summary"]["avg_duration_ms"] == before["summary"]["avg_duration_ms"]
    previous = run_async(source_db.get_dashboard_usage_summary(start, end))
    assert previous["requests"] == 1
    assert previous["cost"] == pytest.approx(0.3)
    filtered = run_async(source_db.get_dashboard_usage("hour", start, end, api_key_id=7))
    assert filtered["summary"]["requests"] == 0
    assert filtered["series"] == []
    assert filtered["breakdowns"]["provider_costs"] == []


def test_old_partial_hour_is_marked_inexact(source_db):
    event = _charge("legacy", occurred_at=datetime(2020, 1, 1, 10, 5, tzinfo=UTC))
    source_db.accept_accounting_event(event)
    with sqlite3.connect(source_db.db_path) as conn:
        conn.execute("DELETE FROM tokens_usage")
    start = datetime(2020, 1, 1, 10, 10, tzinfo=UTC)
    end = datetime(2020, 1, 1, 10, 20, tzinfo=UTC)
    result = run_async(source_db.get_dashboard_usage("hour", start, end))
    assert result["summary"]["historical_boundary_inexact"] is True
    assert result["series"][0]["requests"] == 1
    filtered = run_async(source_db.get_dashboard_usage("hour", start, end, api_key_id=7))
    assert filtered["summary"]["requests"] == 0
    assert filtered["series"] == []


def test_first_archive_migration_recovers_projected_outbox_once(source_db):
    components = (
        BillingComponent("a", "a", _usage(cost=0.1), CostSource.UPSTREAM),
        BillingComponent("b", "b", _usage(cost=0.2), CostSource.UPSTREAM),
    )
    event = replace(_charge("recovered", occurred_at=datetime(2020, 1, 1, 10, 5, tzinfo=UTC)),
                    components=components, usage=build_component_sum_usage(components),
                    cost_source=CostSource.COMPONENT_SUM)
    source_db.accept_accounting_event(event)
    source_db.mark_accounting_event_projected(event.event_id, event.billing_fingerprint,
                                              datetime(2020, 1, 2, tzinfo=UTC))
    with sqlite3.connect(source_db.db_path) as conn:
        conn.execute("DELETE FROM tokens_usage")
        conn.execute("DELETE FROM usage_hourly")
        conn.execute("DROP TABLE usage_retained_timeline")
        conn.execute("DROP TABLE usage_retained_provider_costs")
    source_db._init_retained_analytics()
    source_db._init_retained_analytics()
    start = datetime(2020, 1, 1, 10, 0, tzinfo=UTC)
    end = datetime(2020, 1, 1, 10, 10, tzinfo=UTC)
    result = run_async(source_db.get_dashboard_usage("hour", start, end))
    assert result["summary"]["requests"] == 1
    assert result["series"][0]["requests"] == 1
    assert result["summary"]["recovered_requests"] == 1
    assert result["summary"]["cost"] == pytest.approx(0.3)
    assert result["summary"]["avg_duration_ms"] is None
    assert {r["label"]: r["cost"] for r in result["breakdowns"]["provider_costs"]} == pytest.approx(
        {"a": 0.1, "b": 0.2}
    )


def test_activity_records_expose_saved_cost_sources(source_db):
    source_db.accept_accounting_event(_charge("upstream-zero", usage=_usage(cost=0)))
    source_db.accept_accounting_event(replace(_charge("registry"), cost_source=CostSource.TOKEN_REGISTRY))
    components = (
        BillingComponent("a", "a", _usage(cost=0.1), CostSource.UPSTREAM),
        BillingComponent("b", "b", _usage(cost=0.2), CostSource.TOKEN_REGISTRY),
    )
    source_db.accept_accounting_event(replace(
        _charge("mixed"), components=components,
        usage=build_component_sum_usage(components), cost_source=CostSource.COMPONENT_SUM,
    ))
    source_db.accept_accounting_event(_charge("old"))
    with sqlite3.connect(source_db.db_path) as conn:
        conn.execute("DELETE FROM accounting_outbox WHERE event_id = 'old'")
    records = {row["cost_source"]: row for row in run_async(source_db.get_latest_usage_records())}
    assert set(records) == {"upstream", "token_registry", "mixed", "unknown"}
    assert records["upstream"]["cost"] == 0
    assert len(run_async(source_db.get_latest_usage_records(api_key_id=999))) == 0


def test_saved_nested_pricing_records_cache_discount_and_upstream_cost(source_db):
    import json
    from llm_gateway_core.api.v1.admin_pricing import ModelPricing, patch_provider_pricing
    from llm_gateway_core.utils.usage_tracking import (
        apply_rate_based_cost, build_model_cost_rate_registry, extract_tokens_usage,
    )

    source = json.dumps([{"provider-a": {"models": {"model-a": {"pricing": {
        "input_rate": 2, "output_rate": 4, "cached_input_rate": 1,
    }}}}}])
    saved = patch_provider_pricing(source, [ModelPricing(provider="provider-a", model="model-a", input_rate=3, output_rate=5)])
    registry = build_model_cost_rate_registry({"provider-a": json.loads(saved)[0]["provider-a"]})
    for event_id, upstream_cost, expected in (("local", None, 6.0), ("upstream", 0.25, 0.25)):
        usage_payload = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000,
                         "prompt_tokens_details": {"cached_tokens": 1_000_000}}
        if upstream_cost is not None:
            usage_payload["cost"] = upstream_cost
        usage = extract_tokens_usage({"usage": usage_payload})
        apply_rate_based_cost(usage, registry, provider="provider-a", model="model-a")
        event = replace(_charge(event_id), usage=AccountingUsage(
            prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"], cached_tokens=usage["cached_tokens"], cost=usage["cost"]),
            cost_source=CostSource.UPSTREAM if upstream_cost is not None else CostSource.TOKEN_REGISTRY)
        source_db.accept_accounting_event(event)
        row = _usage_row(source_db, event_id)
        assert row["cost"] == pytest.approx(expected)
        assert row["cached_tokens"] == 1_000_000
