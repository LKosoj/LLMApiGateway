"""Browser tests for the report pages: Live now, Model failures, My key.

Route-level access is covered in tests/test_report_pages.py; here the pages'
own rendering runs against mocked API responses.
"""

from __future__ import annotations

import json
from datetime import datetime, UTC

import pytest
from playwright.sync_api import Page, expect

from tests.test_r5_2_ui_acceptance_browser import (
    MASTER_KEY,
    _assert_axe_no_high_impact,
    _create_virtual_key,
    _login,
    r5_2_server,
)

__all__ = ["r5_2_server"]
pytestmark = pytest.mark.browser


def _route_json(page: Page, url_pattern: str, payload) -> None:
    page.route(url_pattern, lambda route: route.fulfill(json=payload))


def _current_hour_key() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:00:00")


def _today_key() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _dashboard(**overrides) -> dict:
    payload = {
        "filters": {"bucket": "hour"},
        "totals": {"requests": 0, "total_tokens": 0, "cost": 0},
        "series": {"usage": []},
        "breakdowns": {"providers": [], "resolved_targets": [], "api_keys": [], "x_titles": []},
        "reliability": {"fallback": {}, "rejections": {}},
        "recent_records": [],
        "filter_options": {},
    }
    payload.update(overrides)
    return payload


def _status_row(**overrides) -> dict:
    row = {
        "provider": "openrouter",
        "model": "kimi-k2",
        "upstream_key_fingerprint": "abcd1234",
        "health_status": "healthy",
        "last_checked_at": datetime.now(UTC).isoformat(),
        "last_error": None,
        "cooldown_remaining_seconds": 0,
        "cooldown_escalation_level": 0,
        "requests_last_minute": 0,
        "requests_last_day": 0,
        "tokens_last_minute": 0,
        "tokens_last_day": 0,
        "observed_limits": {},
    }
    row.update(overrides)
    return row


def test_live_page_shows_running_requests_and_models_under_load(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/api/analytics-dashboard*", _dashboard(
        totals={"requests": 120, "total_tokens": 50000, "cost": 0.42},
        previous={"totals": {"requests": 80, "total_tokens": 50000, "cost": 0}, "fallback": {}},
        series={"usage": [{"time_period": _current_hour_key(), "requests": 30, "total_tokens": 9000, "cost": 0.1}]},
        breakdowns={
            "providers": [],
            "resolved_targets": [{"provider": "openrouter", "model": "kimi-k2", "requests": 80, "cost": 0.3}],
            "api_keys": [{"label": "laptop", "api_key_id": 7, "api_key_name": "laptop", "requests": 90}],
            "x_titles": [],
        },
    ))
    _route_json(page, f"{r5_2_server}/v1/api/usage-records*", {"records": [
        {
            "status": "running", "duration_ms": 45000, "gateway_model": "llmgateway/chat",
            "provider": "openrouter", "model": "kimi-k2", "api_key_id": 7, "x_title": "notes-app",
            "operation": "chat",
        },
        {"status": "completed", "duration_ms": 900, "gateway_model": "llmgateway/chat"},
    ]})
    _route_json(page, f"{r5_2_server}/v1/api/upstream-status", {"rows": [
        _status_row(
            requests_last_minute=6, requests_last_day=80, tokens_last_minute=3000,
            cooldown_remaining_seconds=75,
            observed_limits={"rpm": {"limit": 10, "remaining": 4, "reset_in_seconds": 20}},
        ),
        _status_row(model="idle-model", requests_last_day=0),
    ]})

    page.goto(f"{r5_2_server}/v1/ui/live")

    expect(page.locator("#kpiRunning [data-kpi-value]")).to_have_text("1")
    expect(page.locator("#kpiRunning")).to_have_attribute("data-tone", "warn")
    expect(page.locator("#kpiRpm [data-kpi-value]")).to_have_text("6")
    expect(page.locator("#kpiCost [data-kpi-note]")).to_contain_text("kimi-k2")
    expect(page.locator("#kpiRpm [data-kpi-delta]")).to_have_text("▲ 50% vs the previous 24 hours")
    expect(page.locator("#kpiTpm [data-kpi-delta]")).to_have_text("same as the previous 24 hours")
    expect(page.locator("#kpiCost [data-kpi-delta]")).to_have_text("the previous 24 hours had 0")
    expect(page.locator("#runningBody tr")).to_have_count(1)
    expect(page.locator("#runningBody")).to_contain_text("llmgateway/chat")
    expect(page.locator("#runningBody")).to_contain_text("laptop")
    expect(page.locator("#whoList")).to_contain_text("laptop")
    # Only models that served traffic in 24 h are listed.
    expect(page.locator("#targetsBody tr")).to_have_count(1)
    expect(page.locator("#targetsBody")).to_contain_text("6 of 10")
    expect(page.locator("#targetsBody")).to_contain_text("Cooling down · 1:15")
    _assert_axe_no_high_impact(page, "document")

    page.click("#pauseBtn")
    expect(page.locator("#pauseBtn")).to_have_text("Resume updates")
    expect(page.locator("#pauseBtn")).to_have_attribute("aria-pressed", "true")


def test_failures_page_lists_unavailable_targets_and_resumes_a_pause(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    pauses = [{
        "provider": "groq", "upstream_key_fingerprint": "ffff9999", "model": None,
        "reason": "maintenance", "remaining_seconds": 600,
    }]
    resume_bodies: list[dict] = []

    def handle_pauses(route):
        route.fulfill(json={"targets": [], "pauses": pauses})

    def handle_resume(route):
        resume_bodies.append(json.loads(route.request.post_data or "{}"))
        pauses.clear()
        route.fulfill(json={"pauses": []})

    page.route(f"{r5_2_server}/v1/admin/upstream-pauses", handle_pauses)
    page.route(f"{r5_2_server}/v1/admin/upstream-pauses/resume", handle_resume)
    _route_json(page, f"{r5_2_server}/v1/api/upstream-status", {"rows": [
        _status_row(cooldown_remaining_seconds=120, last_error="HTTP 429", cooldown_escalation_level=2),
        _status_row(model="healthy-model"),
    ]})
    _route_json(page, f"{r5_2_server}/v1/api/analytics-dashboard*", _dashboard(reliability={
        "fallback": {
            "summary": {"attempts": 200, "successes": 190, "errors": 10},
            "requests": {"total": 50, "rescued": 3, "failed": 1},
            "series": [{"time_period": _current_hour_key(), "attempts": 20, "successes": 15, "errors": 5}],
            "error_types": [{"label": "http_429", "errors": 7}, {"label": "http_502", "errors": 3}],
            "upstream": [
                {"provider": "openrouter", "model": "kimi-k2", "upstream_key_fingerprint": "abcd1234",
                 "attempts": 40, "successes": 30, "errors": 10, "success_rate": 75.0,
                 "avg_duration_ms": 1500, "top_error_type": "http_429"},
            ],
        },
        "rejections": {},
    }, previous={"totals": {}, "fallback": {
        "summary": {"attempts": 100, "successes": 100, "errors": 0},
        "requests": {"total": 30, "rescued": 3, "failed": 2},
    }}))
    _route_json(page, f"{r5_2_server}/v1/api/fallback-records*", {"records": [{
        "request_id": "req-1", "timestamp": datetime.now(UTC).isoformat(),
        "gateway_model": "llmgateway/chat", "x_title": "notes-app", "success": True,
        "total_duration_ms": 2500, "attempts": [
            {"provider": "openrouter", "model": "kimi-k2", "success": False, "error_type": "http_429",
             "error_message": "rate limited", "duration_ms": 500},
            {"provider": "groq", "model": "llama", "success": True, "error_type": None, "duration_ms": 2000},
        ],
    }], "total_records": 1})

    page.goto(f"{r5_2_server}/v1/ui/failures")

    expect(page.locator("#kpiUnavailable [data-kpi-value]")).to_have_text("2 of 3")
    expect(page.locator("#kpiNotRescued [data-kpi-value]")).to_have_text("1")
    expect(page.locator("#kpiNotRescued")).to_have_attribute("data-tone", "bad")
    expect(page.locator("#kpiRescued [data-kpi-note]")).to_contain_text("of 4 requests")
    # Fewer unrescued requests is good news, new failed attempts are bad news.
    expect(page.locator("#kpiNotRescued [data-kpi-delta]")).to_have_text("▼ 50% vs the previous period")
    expect(page.locator("#kpiNotRescued [data-kpi-delta]")).to_have_attribute("data-tone", "ok")
    expect(page.locator("#kpiRescued [data-kpi-delta]")).to_have_text("same as the previous period")
    expect(page.locator("#kpiFailedAttempts [data-kpi-delta]")).to_have_text("the previous period had 0")
    expect(page.locator("#kpiFailedAttempts [data-kpi-delta]")).to_have_attribute("data-tone", "bad")
    expect(page.locator("#downList .rp-down-card")).to_have_count(2)
    expect(page.locator("#downList")).to_contain_text("HTTP 429")
    expect(page.locator("#downList")).to_contain_text("cooldown level 2")
    expect(page.locator("#downList")).to_contain_text("all models of the key")
    expect(page.locator("#whyList")).to_contain_text("Rate limit · http_429")
    expect(page.locator("#whyList")).to_contain_text("Provider server error · http_502")
    expect(page.locator("#reliabilityBody")).to_contain_text("75%")
    expect(page.locator("#chainsBody")).to_contain_text("rescued")
    expect(page.locator("#chainsBody .rp-hop")).to_have_count(2)
    _assert_axe_no_high_impact(page, "document")

    page.get_by_role("button", name="Remove pause").click()

    expect(page.locator("#downList .rp-down-card")).to_have_count(1)
    assert resume_bodies == [{"provider": "groq", "upstream_key_fingerprint": "ffff9999", "model": None}]


def _failures_routes(page: Page, base_url: str, *, status_rows: list[dict], targets: list[dict]) -> dict:
    """Mocks the failures page APIs; returns the recorded POST bodies and dashboard URLs."""
    seen: dict = {"health": [], "pause": [], "dashboard": []}

    def handle_pauses(route):
        if route.request.method == "POST":
            seen["pause"].append(json.loads(route.request.post_data or "{}"))
        route.fulfill(json={"targets": targets, "pauses": []})

    def handle_health(route):
        seen["health"].append(json.loads(route.request.post_data or "{}"))
        route.fulfill(json={"checked": 1, "results": []})

    def handle_dashboard(route):
        seen["dashboard"].append(route.request.url)
        filtered = "model=" in route.request.url
        route.fulfill(json=_dashboard(reliability={"fallback": {
            "summary": {"attempts": 10, "successes": 6, "errors": 4},
            "requests": {"total": 4, "rescued": 3, "failed": 1},
            "series": [{"time_period": _current_hour_key(), "attempts": 10, "successes": 6, "errors": 4}],
            "error_types": [{"label": "read_timeout" if filtered else "http_429", "errors": 4}],
            "upstream": [{
                "provider": "openrouter", "model": "kimi-k2", "upstream_key_fingerprint": "abcd1234",
                "attempts": 10, "successes": 6, "errors": 4, "success_rate": 60.0,
                "avg_duration_ms": 900, "top_error_type": "http_429",
            }],
        }, "rejections": {}}))

    page.route(f"{base_url}/v1/admin/upstream-pauses", handle_pauses)
    page.route(f"{base_url}/v1/api/upstream-health/run", handle_health)
    page.route(f"{base_url}/v1/api/analytics-dashboard*", handle_dashboard)
    _route_json(page, f"{base_url}/v1/api/upstream-status", {"rows": status_rows})
    _route_json(page, f"{base_url}/v1/api/fallback-records*", {"records": [], "total_records": 0})
    return seen


def test_failures_page_checks_one_target_and_pauses_a_model(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    seen = _failures_routes(
        page,
        r5_2_server,
        status_rows=[
            _status_row(health_status="error", last_error="HTTP 502"),
            _status_row(model="glm-4.6"),
            _status_row(provider="groq", model="llama", upstream_key_fingerprint="ffff9999"),
        ],
        targets=[
            {"provider": "openrouter", "upstream_key_fingerprint": "abcd1234"},
            {"provider": "groq", "upstream_key_fingerprint": "ffff9999"},
        ],
    )

    page.goto(f"{r5_2_server}/v1/ui/failures")
    card = page.locator("#downList .rp-down-card")
    expect(card).to_have_count(1)
    assert "compare=previous" in seen["dashboard"][0]

    card.get_by_role("button", name="Check now").click()
    expect(page.locator("#updatedAt")).to_contain_text("Checked 1 model")
    assert seen["health"] == [{"provider": "openrouter", "model": "kimi-k2", "upstream_key_fingerprint": "abcd1234"}]

    # "Pause" on a card opens the form prefilled with that key and model.
    page.locator("#downList .rp-down-card").get_by_role("button", name="Pause").click()
    expect(page.locator("#pauseDetails")).to_have_attribute("open", "")
    expect(page.locator("#pauseKey")).to_have_value("openrouter|abcd1234")
    expect(page.locator("#pauseModel")).to_have_value("kimi-k2")
    expect(page.locator("#pauseReason")).to_be_focused()
    expect(page.locator("#pauseModels option")).to_have_count(2)
    _assert_axe_no_high_impact(page, "document")

    # Another key, the whole key (no model), 90 minutes.
    page.select_option("#pauseKey", "groq|ffff9999")
    expect(page.locator("#pauseModels option")).to_have_count(1)
    page.fill("#pauseModel", "")
    page.fill("#pauseMinutes", "90")
    page.fill("#pauseReason", "provider maintenance")
    page.click("#pauseSubmit")

    expect(page.locator("#pauseDetails")).not_to_have_attribute("open", "")
    assert seen["pause"] == [{
        "provider": "groq", "upstream_key_fingerprint": "ffff9999", "model": None,
        "duration_seconds": 5400, "reason": "provider maintenance",
    }]


def test_failures_page_pauses_two_models_of_one_provider_from_their_cards(page: Page, r5_2_server: str):
    """Each card's Pause button pauses that card, even if the form still shows the previous one."""
    _login(page.context, r5_2_server, MASTER_KEY)
    seen = _failures_routes(
        page,
        r5_2_server,
        status_rows=[
            _status_row(
                model="model-a", upstream_key_fingerprint="aaaa1111",
                health_status="error", last_error="HTTP 429",
            ),
            _status_row(
                model="model-b", upstream_key_fingerprint="bbbb2222",
                health_status="error", last_error="HTTP 502",
            ),
        ],
        targets=[
            {"provider": "openrouter", "upstream_key_fingerprint": "aaaa1111"},
            {"provider": "openrouter", "upstream_key_fingerprint": "bbbb2222"},
        ],
    )

    page.goto(f"{r5_2_server}/v1/ui/failures")
    cards = page.locator("#downList .rp-down-card")
    expect(cards).to_have_count(2)

    cards.filter(has_text="model-a").get_by_role("button", name="Pause").click()
    expect(page.locator("#pauseKey")).to_have_value("openrouter|aaaa1111")
    expect(page.locator("#pauseModel")).to_have_value("model-a")
    page.fill("#pauseReason", "first outage")
    page.click("#pauseSubmit")
    expect(page.locator("#pauseDetails")).not_to_have_attribute("open", "")
    expect(page.locator("#pauseModel")).to_have_value("")

    cards.filter(has_text="model-b").get_by_role("button", name="Pause").click()
    expect(page.locator("#pauseKey")).to_have_value("openrouter|bbbb2222")
    expect(page.locator("#pauseModel")).to_have_value("model-b")
    # Reloading the page data while the form is open must keep this card selected.
    page.select_option("#rangeSelect", "7d")
    expect(page.locator("#errorsHint")).to_have_text("failed attempts per day")
    expect(page.locator("#pauseKey")).to_have_value("openrouter|bbbb2222")
    expect(page.locator("#pauseModel")).to_have_value("model-b")
    # The fields can still be put back to the first pause. The card click wins.
    page.evaluate("""() => {
        document.querySelector('#pauseKey').value = 'openrouter|aaaa1111';
        document.querySelector('#pauseModel').value = 'model-a';
    }""")
    page.fill("#pauseReason", "second outage")
    page.click("#pauseSubmit")

    expect(page.locator("#pauseDetails")).not_to_have_attribute("open", "")
    assert seen["pause"] == [
        {
            "provider": "openrouter", "upstream_key_fingerprint": "aaaa1111", "model": "model-a",
            "duration_seconds": 1800, "reason": "first outage",
        },
        {
            "provider": "openrouter", "upstream_key_fingerprint": "bbbb2222", "model": "model-b",
            "duration_seconds": 1800, "reason": "second outage",
        },
    ]


def test_failures_page_opens_a_chart_for_one_model(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    seen = _failures_routes(page, r5_2_server, status_rows=[_status_row()], targets=[])

    page.goto(f"{r5_2_server}/v1/ui/failures")
    expect(page.locator("#modelDetail")).to_be_hidden()
    page.locator("#reliabilityBody").get_by_role("button", name="kimi-k2 · openrouter").click()

    expect(page.locator("#modelDetail")).to_be_visible()
    expect(page.locator("#modelDetailTitle")).to_have_text("kimi-k2 · openrouter · key …1234")
    expect(page.locator("#modelDetailTitle")).to_be_focused()
    expect(page.locator("#modelDetailWhy")).to_contain_text("read_timeout")
    expect(page.locator("#modelDetailChart svg")).to_have_count(1)
    filtered = [url for url in seen["dashboard"] if "model=" in url]
    assert filtered and "provider=openrouter" in filtered[-1]
    assert "upstream_key_fingerprint=abcd1234" in filtered[-1]
    _assert_axe_no_high_impact(page, "document")

    # Switching the period reloads the open chart for the new range.
    page.select_option("#rangeSelect", "7d")
    expect(page.locator("#modelDetailHint")).to_have_text("failed attempts per day")
    assert any("range=7d" in url and "model=" in url for url in seen["dashboard"])

    page.click("#modelDetailClose")
    expect(page.locator("#modelDetail")).to_be_hidden()


def test_live_page_opens_a_chart_for_one_model(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    dashboard_urls: list[str] = []

    def handle_dashboard(route):
        dashboard_urls.append(route.request.url)
        requests = 7 if "model=" in route.request.url else 30
        route.fulfill(json=_dashboard(
            totals={"requests": requests, "total_tokens": 100, "cost": 0},
            series={"usage": [{"time_period": _current_hour_key(), "requests": requests}]},
        ))

    page.route(f"{r5_2_server}/v1/api/analytics-dashboard*", handle_dashboard)
    _route_json(page, f"{r5_2_server}/v1/api/usage-records*", {"records": []})
    _route_json(page, f"{r5_2_server}/v1/api/upstream-status", {"rows": [
        _status_row(requests_last_minute=2, requests_last_day=7),
    ]})

    page.goto(f"{r5_2_server}/v1/ui/live")
    # No "previous" block in the payload: no comparison line either.
    expect(page.locator("#kpiRpm [data-kpi-value]")).to_have_text("2")
    expect(page.locator("#kpiRpm [data-kpi-delta]")).to_have_count(0)
    assert "compare=previous" in dashboard_urls[0]

    page.locator("#targetsBody").get_by_role("button", name="kimi-k2 · openrouter").click()

    expect(page.locator("#modelDetail")).to_be_visible()
    expect(page.locator("#modelDetailTitle")).to_have_text("kimi-k2 · openrouter")
    expect(page.locator("#modelDetailTitle")).to_be_focused()
    expect(page.locator("#modelDetailChart svg")).to_have_attribute(
        "aria-label", "Requests to kimi-k2 per hour over 24 hours",
    )
    filtered = [url for url in dashboard_urls if "model=" in url]
    assert filtered and "provider=openrouter" in filtered[-1]
    assert "upstream_key_fingerprint=abcd1234" in filtered[-1]
    _assert_axe_no_high_impact(page, "document")

    page.click("#modelDetailClose")
    expect(page.locator("#modelDetail")).to_be_hidden()


def test_phone_bottom_nav_links_main_sections_and_opens_the_drawer(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.set_viewport_size({"width": 390, "height": 844})

    page.goto(f"{r5_2_server}/v1/ui/failures")

    bar = page.locator(".gateway-bottom-nav")
    expect(bar).to_be_visible()
    expect(bar.locator(".gateway-bottom-nav-link")).to_have_text(["Live", "Failures", "Activity", "Menu"])
    expect(bar.locator('[aria-current="page"]')).to_have_text("Failures")
    for entry in bar.locator(".gateway-bottom-nav-link").all():
        box = entry.bounding_box()
        assert box is not None and box["height"] >= 44
    # The page reserves room so the bar never covers the last content.
    padding = page.evaluate("parseFloat(getComputedStyle(document.body).paddingBottom)")
    assert padding >= 56
    _assert_axe_no_high_impact(page, "document")

    bar.get_by_role("button", name="Menu").click()
    expect(page.locator("#gateway-sidebar")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#gateway-sidebar")).to_be_hidden()

    page.set_viewport_size({"width": 1280, "height": 900})
    expect(bar).to_be_hidden()


def test_my_key_page_warns_about_a_low_budget_and_explains_rejections(page: Page, r5_2_server: str):
    virtual_key = _create_virtual_key(page.context, r5_2_server)
    _login(page.context, r5_2_server, virtual_key)
    _route_json(page, f"{r5_2_server}/v1/api/quota/keys", [{
        "key_id": 3, "name": "laptop", "disabled": False,
        "rpm": {"current": 3, "limit": 60, "reset_in_seconds": 30},
        "tpm": {"current": 1200, "limit": None, "reset_in_seconds": 30},
        "budget": {"spent_usd": 4.62, "limit_usd": 5.0, "reserved_usd": 0, "remaining_usd": 0.38, "period": "monthly", "reset_at": "2026-11-01T00:00:00+00:00"},
        "allowed_models": ["llmgateway/chat", "llmgateway/code"],
        "fallback_events_24h": 0,
    }])
    _route_json(page, f"{r5_2_server}/v1/api/analytics-dashboard*", _dashboard(
        series={"usage": [{"time_period": _today_key(), "requests": 148, "cost": 0.7}]},
        reliability={"fallback": {}, "rejections": {
            "summary": {"rejections": 9},
            "recent": [{
                "timestamp": datetime.now(UTC).isoformat(), "category": "rate_limited",
                "reason": "rpm limit reached", "status_code": 429, "path": "/v1/chat/completions",
            }],
        }},
    ))

    page.goto(f"{r5_2_server}/v1/ui/my-key")

    expect(page.locator("#keyHeading")).to_have_text("laptop")
    expect(page.locator("#callout")).to_be_visible()
    # $0.38 left at $0.10/day (0.7 over the last 7 days) lasts about 3 days.
    expect(page.locator("#calloutTitle")).to_contain_text("about 3 days")
    expect(page.locator("#budgetHeading")).to_have_text("Monthly budget")
    expect(page.locator("#factRpm")).to_have_text("3 of 60")
    expect(page.locator("#factTpm")).to_contain_text("no limit")
    expect(page.locator("#factToday")).to_have_text("148")
    expect(page.locator("#modelList")).to_have_text("llmgateway/chat, llmgateway/code")
    expect(page.locator("#baseUrl")).to_have_text(f"{r5_2_server}/v1")
    expect(page.locator("#rejectionsHint")).to_have_text("9 in 30 days")
    expect(page.locator("#rejectionsBody")).to_contain_text("Too many requests")
    expect(page.locator("#rejectionsBody")).to_contain_text("add a pause between requests")
    expect(page.locator("#masterNote")).to_be_hidden()
    _assert_axe_no_high_impact(page, "document")


def test_my_key_page_has_no_spend_chart_without_spending(page: Page, r5_2_server: str):
    virtual_key = _create_virtual_key(page.context, r5_2_server)
    _login(page.context, r5_2_server, virtual_key)
    _route_json(page, f"{r5_2_server}/v1/api/analytics-dashboard*", _dashboard(
        series={"usage": [{"time_period": _today_key(), "requests": 3, "cost": 0}]},
    ))

    page.goto(f"{r5_2_server}/v1/ui/my-key")

    expect(page.locator("#spendChart")).to_have_text("No spending in the last 14 days.")
    expect(page.locator("#spendChart svg")).to_have_count(0)


def test_my_key_page_points_the_master_to_quota(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)

    page.goto(f"{r5_2_server}/v1/ui/my-key")

    expect(page.locator("#masterNote")).to_be_visible()
    expect(page.locator("#masterNote a")).to_have_attribute("href", "/v1/ui/quota")
    expect(page.locator("#keyContent")).to_be_hidden()


def test_admin_pages_drop_the_page_card_and_grey_buttons(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    # A button with no author styles, the grey browser default a page button must not look like.
    browser_default_js = """() => {
        const host = document.createElement('div');
        const probe = document.createElement('button');
        host.attachShadow({mode: 'open'}).appendChild(probe);
        document.body.appendChild(host);
        const bg = getComputedStyle(probe).backgroundColor;
        host.remove();
        return bg;
    }"""
    accent_js = """() => {
        const probe = document.createElement('div');
        probe.style.background = 'var(--accent)';
        document.body.appendChild(probe);
        const bg = getComputedStyle(probe).backgroundColor;
        probe.remove();
        return bg;
    }"""

    page.goto(f"{r5_2_server}/v1/ui/activity")

    expect(page.locator(".container")).to_have_css("box-shadow", "none")
    expect(page.locator(".container")).to_have_css("background-color", "rgba(0, 0, 0, 0)")
    expect(page.locator("h1")).to_have_css("font-size", "26px")
    browser_grey = page.evaluate(browser_default_js)
    for button_id in ("#resetFiltersBtn", "#refreshBtn"):
        background = page.locator(button_id).evaluate("el => getComputedStyle(el).backgroundColor")
        assert background != browser_grey, button_id
    expect(page.locator("#applyFiltersBtn")).to_have_css("background-color", page.evaluate(accent_js))

    # The legacy analytics page keeps its card.
    page.goto(f"{r5_2_server}/v1/ui/usage-stats")
    expect(page.locator(".container").first).not_to_have_css("box-shadow", "none")


def test_failures_page_30d_range_first_attempt_and_chains_filter_pagination(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    seen_dashboards: list[str] = []
    seen_chains: list[str] = []

    def make_chain(index: int, *, model: str = "kimi-k2", provider: str = "openrouter") -> dict:
        return {
            "request_id": f"req-{index}",
            "timestamp": datetime.now(UTC).isoformat(),
            "gateway_model": "llmgateway/chat",
            "x_title": "notes-app",
            "success": True,
            "total_duration_ms": 1200,
            "attempts": [
                {
                    "provider": provider,
                    "model": model,
                    "success": False,
                    "error_type": "http_429",
                    "error_message": "rate limited",
                    "duration_ms": 400,
                },
                {
                    "provider": "groq",
                    "model": "llama-3.3",
                    "success": True,
                    "error_type": None,
                    "duration_ms": 800,
                },
            ],
        }

    def handle_dashboard(route):
        seen_dashboards.append(route.request.url)
        route.fulfill(json=_dashboard(
            totals={
                "requests": 50,
                "total_tokens": 0,
                "cost": 0,
                "fallback_tracked_requests": 50,
                "first_attempt_requests": 46,
            },
            reliability={
                "fallback": {
                    "summary": {"attempts": 200, "successes": 190, "errors": 10},
                    "requests": {"total": 50, "rescued": 3, "failed": 1},
                    "series": [{"time_period": _today_key(), "attempts": 20, "successes": 15, "errors": 5}],
                    "error_types": [{"label": "http_429", "errors": 10}],
                    "upstream": [],
                },
                "rejections": {},
            },
        ))

    def handle_chains(route):
        seen_chains.append(route.request.url)
        url = route.request.url
        if "model=claude" in url:
            route.fulfill(json={
                "records": [make_chain(99, model="claude-3.5", provider="anthropic")],
                "total_records": 1,
            })
            return
        if "offset=10" in url:
            route.fulfill(json={
                "records": [make_chain(i) for i in range(11, 16)],
                "total_records": 15,
            })
            return
        route.fulfill(json={
            "records": [make_chain(i) for i in range(1, 11)],
            "total_records": 15,
        })

    _route_json(page, f"{r5_2_server}/v1/admin/upstream-pauses", {"targets": [], "pauses": []})
    _route_json(page, f"{r5_2_server}/v1/api/upstream-status", {"rows": [_status_row()]})
    page.route(f"{r5_2_server}/v1/api/analytics-dashboard*", handle_dashboard)
    page.route(f"{r5_2_server}/v1/api/fallback-records*", handle_chains)

    page.goto(f"{r5_2_server}/v1/ui/failures")

    # First-attempt success note rendered alongside preserved rescued note.
    expect(page.locator("#kpiRescued [data-kpi-note]")).to_contain_text("of 4 requests")
    expect(page.locator("#kpiRescued [data-kpi-extra]")).to_have_text("First-attempt success: 92% (46 of 50)")

    # 30d range option works and fetches range=30d.
    page.select_option("#rangeSelect", "30d")
    expect(page.locator("#errorsHint")).to_have_text("failed attempts per day")
    assert any("range=30d" in url for url in seen_dashboards)

    # Pagination shows 1–10 of 15 and pages to 11–15 of 15.
    expect(page.locator("#chainsPagination")).to_be_visible()
    expect(page.locator("#chainsPageInfo")).to_have_text("1–10 of 15")
    expect(page.locator("#chainsPrevBtn")).to_be_disabled()
    expect(page.locator("#chainsNextBtn")).to_be_enabled()
    expect(page.locator("#chainsBody tr")).to_have_count(10)

    page.click("#chainsNextBtn")
    expect(page.locator("#chainsPageInfo")).to_have_text("11–15 of 15")
    expect(page.locator("#chainsBody tr")).to_have_count(5)
    expect(page.locator("#chainsPrevBtn")).to_be_enabled()
    expect(page.locator("#chainsNextBtn")).to_be_disabled()
    assert any("offset=10" in url for url in seen_chains)

    # Filtering resets offset to 0 and forwards model & provider query params.
    page.fill("#chainsModelFilter", "claude")
    page.fill("#chainsProviderFilter", "anthropic")
    page.locator("#chainsProviderFilter").press("Enter")
    expect(page.locator("#chainsBody tr")).to_have_count(1)
    expect(page.locator("#chainsBody")).to_contain_text("claude-3.5")
    expect(page.locator("#chainsPagination")).to_be_hidden()
    assert any("model=claude" in url and "provider=anthropic" in url and "offset=0" in url for url in seen_chains)

    _assert_axe_no_high_impact(page, "document")


def test_live_page_who_metric_toggle_and_running_request_drawer(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/api/analytics-dashboard*", _dashboard(
        totals={"requests": 60, "total_tokens": 10000, "cost": 0.30},
        series={"usage": [{"time_period": _current_hour_key(), "requests": 60, "total_tokens": 10000, "cost": 0.30}]},
        breakdowns={
            "providers": [],
            "resolved_targets": [],
            "api_keys": [
                {"label": "alpha", "api_key_id": 1, "api_key_name": "alpha", "requests": 50, "total_tokens": 1000, "cost": 0.05},
                {"label": "beta", "api_key_id": 2, "api_key_name": "beta", "requests": 10, "total_tokens": 9000, "cost": 0.25},
            ],
            "x_titles": [],
        },
    ))
    _route_json(page, f"{r5_2_server}/v1/api/usage-records*", {"records": [
        {
            "request_id": "req-live-42",
            "timestamp": "2026-11-26T20:00:00+00:00",
            "status": "running",
            "duration_ms": 12000,
            "gateway_model": "llmgateway/chat",
            "provider": "openrouter",
            "model": "kimi-k2",
            "api_key_id": 2,
            "x_title": "ide-client",
            "operation": "chat",
            "prompt_tokens": 512,
            "completion_tokens": 128,
        },
    ]})
    _route_json(page, f"{r5_2_server}/v1/api/upstream-status", {"rows": [_status_row(requests_last_day=10)]})

    page.goto(f"{r5_2_server}/v1/ui/live")

    # Default metric is Requests: alpha leads.
    expect(page.locator("#whoHint")).to_have_text("requests in 24 h")
    expect(page.locator("#whoList .rp-rank-row").first).to_contain_text("alpha")

    # Switch to Tokens: beta leads.
    page.locator("#whoMetric button[data-value='total_tokens']").click()
    expect(page.locator("#whoHint")).to_have_text("tokens in 24 h")
    expect(page.locator("#whoList .rp-rank-row").first).to_contain_text("beta")

    # Switch to Cost: beta leads and its sub-dollar bar fills 100%.
    page.locator("#whoMetric button[data-value='cost']").click()
    expect(page.locator("#whoHint")).to_have_text("spent in 24 h")
    expect(page.locator("#whoList .rp-rank-row").first).to_contain_text("beta")
    top_bar_width = page.locator("#whoList .rp-rank-row").first.locator(".rp-meter i").evaluate("el => el.style.width")
    assert top_bar_width == "100%"

    # Clicking the running row opens the RequestDrawer with full details.
    running_row = page.locator("#runningBody tr").first
    expect(running_row).to_have_attribute("data-clickable", "true")
    running_row.click()

    drawer_title = page.locator("#liveRequestDrawerTitle")
    expect(drawer_title).to_be_visible()
    expect(drawer_title).to_have_text("Running request details")
    drawer_panel = page.locator(".req-drawer-panel")
    expect(drawer_panel).to_contain_text("req-live-42")
    expect(drawer_panel).to_contain_text("Running")
    expect(drawer_panel).to_contain_text("llmgateway/chat")
    expect(drawer_panel).to_contain_text("openrouter")
    expect(drawer_panel).to_contain_text("kimi-k2")
    expect(drawer_panel).to_contain_text("beta")
    expect(drawer_panel).to_contain_text("ide-client")
    expect(drawer_panel).to_contain_text("512")
    expect(drawer_panel).to_contain_text("128")
    _assert_axe_no_high_impact(page, "document")

    page.keyboard.press("Escape")
    expect(drawer_title).to_be_hidden()


@pytest.mark.parametrize(
    ("budget", "models", "title", "left", "reserved"),
    [
        ({"spent_usd": 4, "limit_usd": 5, "reserved_usd": 1, "remaining_usd": 0}, [],
         "No budget currently available", "$0.00 left", "$1.00"),
        ({"spent_usd": 4, "limit_usd": 5, "reserved_usd": 0.5, "remaining_usd": 0.5}, ["model"],
         "The budget is almost used up", "$0.50 left", "$0.50"),
        ({"spent_usd": 5, "limit_usd": 5, "reserved_usd": 0, "remaining_usd": 0}, [],
         "The budget is used up", "$0.00 left", None),
        ({"spent_usd": 2, "limit_usd": None, "reserved_usd": 1, "remaining_usd": None}, ["model"],
         None, "", "$1.00"),
    ],
)
def test_my_key_budget_reservations_and_copy_visibility(page, r5_2_server, budget, models, title, left, reserved):
    virtual_key = _create_virtual_key(page.context, r5_2_server)
    _login(page.context, r5_2_server, virtual_key)
    budget.update(period="none", reset_at=None)
    _route_json(page, f"{r5_2_server}/v1/api/quota/keys", [{
        "key_id": 3, "name": "test", "disabled": False,
        "rpm": {"current": 0, "limit": None}, "tpm": {"current": 0, "limit": None},
        "budget": budget, "allowed_models": models, "fallback_events_24h": 0,
    }])
    _route_json(page, f"{r5_2_server}/v1/api/analytics-dashboard*", _dashboard(
        series={"usage": [{"time_period": _today_key(), "requests": 1, "cost": 0.7}]},
    ))
    page.goto(f"{r5_2_server}/v1/ui/my-key")
    expect(page.locator("#budgetValue")).to_contain_text(f"${budget['spent_usd']:.2f}")
    expect(page.locator("#budgetLeft")).to_contain_text(left)
    if budget["remaining_usd"] == 0:
        expect(page.locator("#budgetLeft")).not_to_contain_text("day")
    if title:
        expect(page.locator("#calloutTitle")).to_contain_text(title)
    else:
        expect(page.locator("#callout")).to_be_hidden()
    if reserved:
        expect(page.locator("#budgetReserved")).to_contain_text(reserved)
    else:
        expect(page.locator("#budgetReserved")).to_be_hidden()
    copy = page.locator('[data-copy="modelList"]')
    if models:
        expect(copy).to_be_visible()
    else:
        expect(copy).to_be_hidden()
