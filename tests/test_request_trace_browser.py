"""Browser tests: попытки запроса в drawer, режим 5xx, итоги в Активности."""

from __future__ import annotations

import json
from datetime import datetime, UTC

import pytest
from playwright.sync_api import Page, expect

from tests.test_r5_2_ui_acceptance_browser import MASTER_KEY, _login, r5_2_server

__all__ = ["r5_2_server"]
pytestmark = pytest.mark.browser

ATTEMPTS = {
    "request_id": "req-trace-1",
    "attempts": [
        {
            "attempt_number": 1, "timestamp": "2026-07-19T10:00:00+00:00",
            "gateway_model": "llmgateway/fast", "provider": "openai", "model": "gpt-a",
            "success": False, "error_type": "http_429", "error_message": "slow down",
            "duration_ms": 120, "cost_usd": 0.000123, "operation": "chat", "upstream_key_fingerprint": "fp-abc",
        },
        {
            "attempt_number": 2, "timestamp": "2026-07-19T10:00:01+00:00",
            "gateway_model": "llmgateway/fast", "provider": "anthropic", "model": "claude-b",
            "success": True, "error_type": None, "error_message": None,
            "duration_ms": 1800, "operation": "chat", "upstream_key_fingerprint": "fp-def",
        },
    ],
}

USAGE_RECORD = {
    "request_id": "req-trace-1", "timestamp": "2026-07-19T10:00:00Z", "api_key_id": 7,
    "operation": "chat", "gateway_model": "llmgateway/fast", "model": "claude-b",
    "provider": "anthropic", "status": "completed", "duration_ms": 1900, "cost": 0.01,
    "prompt_tokens": 120, "completion_tokens": 40, "reasoning_tokens": 15, "cached_tokens": 60,
    "is_estimated": 1, "ttft_ms": 850, "fallback_depth": 1,
    "client_ip": "203.0.113.9", "client_user_agent": "curl/8.5",
}


def _route_attempts(page: Page, base: str, payload=ATTEMPTS, status: int = 200) -> list[str]:
    seen: list[str] = []

    def handle(route):
        seen.append(route.request.url)
        route.fulfill(status=status, json=payload if status == 200 else {"detail": "not found"})

    page.route(f"{base}/v1/api/requests/*/attempts", handle)
    return seen


def test_activity_drawer_shows_attempts_new_fields_totals_and_attempt_mark(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.route(
        f"{r5_2_server}/v1/api/usage-records*",
        lambda route: route.fulfill(json={
            "records": [USAGE_RECORD], "total_records": 1,
            "totals": {"count": 321, "prompt_tokens": 1000, "completion_tokens": 500,
                       "cost": 1.5, "avg_duration_ms": 1200},
        }),
    )
    page.route(f"{r5_2_server}/v1/admin/api-keys*", lambda route: route.fulfill(json={"keys": []}))
    seen = _route_attempts(page, r5_2_server)

    page.goto(f"{r5_2_server}/v1/ui/activity")

    expect(page.locator("#actTotals")).to_be_visible()
    expect(page.locator("#actTotals")).to_contain_text("321")
    expect(page.locator("#actTotals")).to_contain_text("$1.5000")
    expect(page.locator("#actTableBody")).to_contain_text("from attempt 2")

    page.locator("#actTableBody tr").first.click()
    drawer = page.locator(".req-drawer-overlay")
    expect(drawer.locator(".req-attempt")).to_have_count(2)
    expect(drawer.locator(".req-attempt").first).to_contain_text("http_429: slow down")
    expect(drawer.locator(".req-attempt").first).to_contain_text("fp-abc")
    expect(drawer.locator(".req-attempt").first).to_contain_text("Attempt cost: $0.000123")
    expect(drawer.locator(".req-attempt").nth(1)).not_to_contain_text("Attempt cost")
    expect(drawer.locator(".req-attempt").nth(1)).to_contain_text("anthropic / claude-b")
    expect(drawer).to_contain_text("850 ms")
    expect(drawer).to_contain_text("Reasoning tokens")
    expect(drawer).to_contain_text("estimated")
    expect(drawer).to_contain_text("curl/8.5")
    expect(drawer).to_contain_text("203.0.113.9")
    expect(drawer).not_to_contain_text("does not yet persist")
    assert seen and seen[0].endswith("/v1/api/requests/req-trace-1/attempts")


def test_activity_marks_reserved_video_cost_without_token_estimate(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    video = {**USAGE_RECORD, "operation": "video_generation"}
    page.route(
        f"{r5_2_server}/v1/api/usage-records*",
        lambda route: route.fulfill(json={
            "records": [video, {**video, "request_id": "final", "is_estimated": 0}],
            "total_records": 2,
        }),
    )
    _route_attempts(page, r5_2_server)
    page.goto(f"{r5_2_server}/v1/ui/activity")
    rows = page.locator("#actTableBody tr")
    expect(rows.first).to_contain_text("≈$0.0100")
    expect(rows.last).not_to_contain_text("≈")
    rows.first.click()
    drawer = page.locator(".req-drawer-overlay")
    expect(drawer).to_contain_text("≈$0.0100")
    expect(drawer).not_to_contain_text("provider returned no usage")


def test_activity_drawer_without_attempt_log_says_so_on_404(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.route(
        f"{r5_2_server}/v1/api/usage-records*",
        lambda route: route.fulfill(json={"records": [USAGE_RECORD], "total_records": 1}),
    )
    page.route(f"{r5_2_server}/v1/admin/api-keys*", lambda route: route.fulfill(json={"keys": []}))
    _route_attempts(page, r5_2_server, status=404)

    page.goto(f"{r5_2_server}/v1/ui/activity")
    expect(page.locator("#actTotals")).to_be_hidden()
    page.locator("#actTableBody tr").first.click()

    expect(page.locator(".req-drawer-overlay [data-request-attempts]")).to_contain_text("No attempt log found")


def test_activity_server_error_mode_lists_unrescued_requests_opens_drawer_and_exports(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    seen_usage: list[str] = []
    seen_failed: list[str] = []
    page.route(
        f"{r5_2_server}/v1/api/usage-records*",
        lambda route: (seen_usage.append(route.request.url), route.fulfill(json={"records": [], "total_records": 0}))[-1],
    )

    def handle_failed(route):
        seen_failed.append(route.request.url)
        route.fulfill(json={"items": [{
            "request_id": "req-trace-1", "first_timestamp": "2026-07-19T10:00:00+00:00",
            "last_timestamp": "2026-07-19T10:00:02+00:00", "gateway_model": "llmgateway/fast",
            "operation": "chat", "attempts": 3, "last_error_type": "http_500",
            "last_error_message": "upstream exploded", "total_duration_ms": 2500, "api_key_id": 7,
        }], "total": 1})

    page.route(f"{r5_2_server}/v1/api/failed-requests*", handle_failed)
    page.route(f"{r5_2_server}/v1/admin/api-keys*", lambda route: route.fulfill(json={"keys": []}))
    _route_attempts(page, r5_2_server)

    page.goto(f"{r5_2_server}/v1/ui/activity")
    page.select_option("#filterStatus", "server_error")

    expect(page.locator("#failedTable")).to_be_visible()
    expect(page.locator("#actTableBody")).to_be_hidden()
    expect(page.locator("#failedTableBody")).to_contain_text("req-trace-1")
    expect(page.locator("#failedTableBody")).to_contain_text("http_500: upstream exploded")
    expect(page.locator("#actTotals")).to_be_hidden()
    assert seen_failed

    page.locator("#failedTableBody tr").first.click()
    expect(page.locator(".req-drawer-overlay .req-attempt")).to_have_count(2)
    expect(page.locator(".req-drawer-overlay .req-drawer-status-rejected").first).to_have_text("Failed (not rescued)")
    expect(page.locator(".req-drawer-overlay .req-drawer-field-value .req-drawer-status-pill").first).not_to_have_text("Success")
    page.keyboard.press("Escape")

    expect(page.locator("#exportJsonBtn")).to_be_enabled()
    with page.expect_download() as download_info:
        page.locator("#exportJsonBtn").click()
    exported = json.loads(open(download_info.value.path(), encoding="utf-8").read())
    assert exported[0]["request_id"] == "req-trace-1"
    assert exported[0]["last_error_type"] == "http_500"


def test_live_running_drawer_shows_attempts_so_far(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.route(f"{r5_2_server}/v1/api/analytics-dashboard*", lambda route: route.fulfill(json={
        "filters": {"bucket": "hour"}, "totals": {"requests": 0, "total_tokens": 0, "cost": 0},
        "series": {"usage": []},
        "breakdowns": {"providers": [], "resolved_targets": [], "api_keys": [], "x_titles": []},
        "reliability": {"fallback": {}, "rejections": {}}, "recent_records": [], "filter_options": {},
    }))
    page.route(f"{r5_2_server}/v1/api/usage-records*", lambda route: route.fulfill(json={"records": [{
        "request_id": "req-trace-1", "status": "running", "duration_ms": 4000,
        "gateway_model": "llmgateway/fast", "provider": "openai", "model": "gpt-a",
        "api_key_id": 7, "operation": "chat", "timestamp": datetime.now(UTC).isoformat(),
    }]}))
    page.route(f"{r5_2_server}/v1/api/upstream-status", lambda route: route.fulfill(json={"rows": []}))
    _route_attempts(page, r5_2_server)

    page.goto(f"{r5_2_server}/v1/ui/live")
    page.locator("#runningBody tr").first.click()

    expect(page.locator(".req-drawer-overlay .req-attempt")).to_have_count(2)
    expect(page.locator(".req-drawer-overlay")).to_contain_text("http_429")


def test_failures_chain_click_opens_request_drawer_with_attempts(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.route(f"{r5_2_server}/v1/admin/upstream-pauses", lambda route: route.fulfill(json={"targets": [], "pauses": []}))
    page.route(f"{r5_2_server}/v1/api/upstream-status", lambda route: route.fulfill(json={"rows": []}))
    page.route(f"{r5_2_server}/v1/api/analytics-dashboard*", lambda route: route.fulfill(json={
        "filters": {"bucket": "hour"}, "totals": {}, "series": {"usage": []},
        "breakdowns": {"providers": [], "resolved_targets": [], "api_keys": [], "x_titles": []},
        "reliability": {"fallback": {}, "rejections": {}}, "recent_records": [], "filter_options": {},
    }))
    page.route(f"{r5_2_server}/v1/api/fallback-records*", lambda route: route.fulfill(json={"records": [{
        "request_id": "req-trace-1", "timestamp": datetime.now(UTC).isoformat(),
        "gateway_model": "llmgateway/fast", "x_title": "notes-app", "success": True,
        "total_duration_ms": 1920, "operation": "chat", "attempts": [
            {"provider": "openai", "model": "gpt-a", "success": False, "error_type": "http_429", "duration_ms": 120},
            {"provider": "anthropic", "model": "claude-b", "success": True, "error_type": None, "duration_ms": 1800},
        ],
    }], "total_records": 1}))
    seen = _route_attempts(page, r5_2_server)

    page.goto(f"{r5_2_server}/v1/ui/failures")
    page.locator("#chainsBody tr").first.click()

    drawer = page.locator(".req-drawer-overlay")
    expect(drawer).to_contain_text("req-trace-1")
    expect(drawer.locator(".req-attempt")).to_have_count(2)
    expect(drawer.locator(".req-attempt").first).to_contain_text("fp-abc")
    assert seen and seen[0].endswith("/v1/api/requests/req-trace-1/attempts")
