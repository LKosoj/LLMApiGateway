"""Browser tests for UI-D: reserved budget, API provider limits on Quota and the Background jobs page."""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect

from tests.test_r5_2_ui_acceptance_browser import (
    MASTER_KEY,
    _assert_axe_no_high_impact,
    _login,
    r5_2_server,
)
from tests.test_report_pages_browser import _dashboard, _route_json

__all__ = ["r5_2_server"]
pytestmark = pytest.mark.browser


def _create_virtual_key(page: Page, base_url: str) -> str:
    """Create a key by a same-origin fetch from the page: the CSRF check needs Sec-Fetch-Site: same-origin."""
    _login(page.context, base_url, MASTER_KEY)
    page.goto(f"{base_url}/v1/ui/docs")
    created = page.evaluate(
        """async () => {
            const response = await fetch('/v1/admin/api-keys', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({name: 'ui-d-browser-user'}),
            });
            return {status: response.status, body: await response.json()};
        }"""
    )
    assert created["status"] == 201, created
    return str(created["body"]["api_key"])


def _key_card(reserved: float) -> dict:
    return {
        "key_id": 3, "name": "laptop", "disabled": False,
        "rpm": {"current": 3, "limit": 60, "reset_in_seconds": 30},
        "tpm": {"current": 1200, "limit": None, "reset_in_seconds": 30},
        "budget": {
            "spent_usd": 1.0, "reserved_usd": reserved, "remaining_usd": 3.75, "limit_usd": 5.0,
            "period": "monthly", "reset_at": "2026-11-01T00:00:00+00:00",
        },
        "allowed_models": [],
        "fallback_events_24h": 0,
    }


def _limits_payload() -> dict:
    return {"providers": [{
        "provider": "groq",
        "limits": {"rpm": 30, "max_concurrency": 2},
        "models": [{"model": "llama-70b", "limits": {"tpd": 100000}}],
        "keys": [{
            "model": "llama-70b",
            "upstream_key_fingerprint": "abcd1234ef567890",
            "usage": {"requests_last_minute": 4, "requests_last_day": 40, "tokens_last_minute": 900, "tokens_last_day": 9000},
            "observed": {"rpm": {"limit": 60, "remaining": 55, "reset_in_seconds": 20, "source": "header", "observed_at": "x"}},
        }],
    }]}


def test_quota_page_shows_reserved_budget_and_provider_limits(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/api/quota/keys", [_key_card(0.25)])
    _route_json(page, f"{r5_2_server}/v1/admin/upstream-quotas", {"snapshots": []})
    _route_json(page, f"{r5_2_server}/v1/admin/provider-limits", _limits_payload())

    page.goto(f"{r5_2_server}/v1/ui/quota")

    card = page.locator("#quota-card-3")
    expect(card).to_contain_text("Reserved for running requests:")
    expect(card.locator('[data-quota-field="reserved-value"]')).to_have_text("$0.2500")
    section = page.locator("#provider-limits-section")
    expect(section).to_be_visible()
    provider = section.locator('[data-provider-limits-card="groq"]')
    expect(provider).to_contain_text("requests/min: 30")
    expect(provider).to_contain_text("concurrent requests: 2")
    expect(provider).to_contain_text("Limits of model llama-70b")
    expect(provider).to_contain_text("tokens/day: 100")
    expect(provider).to_contain_text("Key …7890, model llama-70b")
    expect(provider).to_contain_text("requests per minute 4, per day 40")
    expect(provider).to_contain_text("55 left of 60, resets in 00:20")
    expect(page.locator("#provider-limits-empty")).to_be_hidden()
    _assert_axe_no_high_impact(page, "document")


def test_quota_page_without_reserved_budget_hides_the_reserved_row(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/api/quota/keys", [_key_card(0)])
    _route_json(page, f"{r5_2_server}/v1/admin/upstream-quotas", {"snapshots": []})
    _route_json(page, f"{r5_2_server}/v1/admin/provider-limits", {"providers": []})

    page.goto(f"{r5_2_server}/v1/ui/quota")

    expect(page.locator("#quota-card-3")).to_be_visible()
    expect(page.locator('[data-quota-field="reserved-label"]')).to_have_count(0)
    expect(page.locator("#provider-limits-empty")).to_have_text(
        "No provider has limits configured, and none has reported its own."
    )
    expect(page.locator("#provider-limits-grid > *")).to_have_count(0)


def test_quota_page_shows_an_error_when_provider_limits_fail(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/api/quota/keys", [_key_card(0)])
    _route_json(page, f"{r5_2_server}/v1/admin/upstream-quotas", {"snapshots": []})
    page.route(f"{r5_2_server}/v1/admin/provider-limits", lambda route: route.fulfill(status=500, json={"detail": "boom"}))

    page.goto(f"{r5_2_server}/v1/ui/quota")

    expect(page.locator("#provider-limits-error")).to_have_text("Could not load provider limits.")
    expect(page.locator("#provider-limits-empty")).to_be_hidden()


def test_quota_page_for_a_virtual_key_has_no_provider_limits_block(page: Page, r5_2_server: str):
    virtual_key = _create_virtual_key(page, r5_2_server)
    _login(page.context, r5_2_server, virtual_key)
    requested: list[str] = []
    page.on("request", lambda request: requested.append(request.url))

    page.goto(f"{r5_2_server}/v1/ui/quota")

    expect(page.locator("#quota-grid .quota-card")).to_have_count(1)
    expect(page.locator("#provider-limits-section")).to_be_hidden()
    assert not any("/v1/admin/provider-limits" in url for url in requested)


def test_my_key_page_shows_reserved_budget(page: Page, r5_2_server: str):
    virtual_key = _create_virtual_key(page, r5_2_server)
    _login(page.context, r5_2_server, virtual_key)
    _route_json(page, f"{r5_2_server}/v1/api/quota/keys", [_key_card(0.5)])
    _route_json(page, f"{r5_2_server}/v1/api/analytics-dashboard*", _dashboard())

    page.goto(f"{r5_2_server}/v1/ui/my-key")

    expect(page.locator("#budgetReserved")).to_have_text("Reserved for running requests: $0.50")

    _route_json(page, f"{r5_2_server}/v1/api/quota/keys", [_key_card(0)])
    page.goto(f"{r5_2_server}/v1/ui/my-key")
    expect(page.locator("#budgetLeft")).to_be_visible()
    expect(page.locator("#budgetReserved")).to_be_hidden()


def _jobs_payload(jobs: list[dict]) -> dict:
    return {"jobs": jobs, "limit": 200, "truncated": False,
            "deep_research": {"state": "running", "active": 1, "capacity": 2}}


def test_jobs_page_lists_jobs_filters_and_shows_deep_research(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    jobs = [
        {"id": "video_abc", "type": "video", "provider": "vprov", "gateway_model": "gw/video",
         "owner": "key:11", "owner_name": "alice", "status": "completed", "created_at": "2026-07-01T10:00:00+00:00"},
        {"id": "pdf-1", "type": "pdf", "provider": "pprov", "gateway_model": "gw/pdf",
         "owner": "master", "owner_name": "master", "status": "unknown", "created_at": "2026-07-01T09:00:00+00:00"},
        {"id": "video_bad", "type": "video", "provider": "vprov", "gateway_model": "gw/video",
         "owner": "master", "owner_name": "master", "status": "failed", "status_error": "quota exceeded",
         "status_updated_at": "2026-07-01T08:30:00+00:00", "created_at": "2026-07-01T08:00:00+00:00"},
    ]
    seen: list[str] = []

    def handle(route):
        seen.append(route.request.url)
        route.fulfill(json=_jobs_payload(jobs))

    page.route(f"{r5_2_server}/v1/admin/jobs*", handle)

    page.goto(f"{r5_2_server}/v1/ui/jobs")

    expect(page.locator("#jobsBody tr")).to_have_count(3)
    expect(page.locator("#jobsBody")).to_contain_text("video_abc")
    expect(page.locator("#jobsBody")).to_contain_text("gw/video")
    expect(page.locator("#jobsBody")).to_contain_text("alice (key:11)")
    expect(page.locator("#jobsBody")).to_contain_text("Completed")
    expect(page.locator("#statusFilter option")).to_have_count(5)
    expect(page.locator("#jobsBody")).to_contain_text("Unknown")
    failed_row = page.locator("#jobsBody tr", has_text="video_bad")
    expect(failed_row.locator(".rp-badge")).to_have_text("Failed")
    expect(failed_row.locator(".rp-badge")).to_have_attribute("data-tone", "bad")
    expect(failed_row).to_contain_text("quota exceeded")
    # «Обновлена» показывает время последнего опроса, а не прочерк
    expect(failed_row.locator("td").last).not_to_have_text("—")
    unknown_row = page.locator("#jobsBody tr", has_text="pdf-1")
    expect(unknown_row.locator("td").last).to_have_text("No poll data")
    expect(failed_row.locator("td").last).to_contain_text("ago")
    expect(page.locator("#kpiDeepResearch [data-kpi-value]")).to_have_text("1 of 2")
    expect(page.locator("#jobsEmpty")).to_be_hidden()
    _assert_axe_no_high_impact(page, "document")

    page.locator("#typeFilter").select_option("pdf")
    page.locator("#statusFilter").select_option("unknown")
    page.wait_for_function(
        "performance.getEntriesByType('resource').some((e) => e.name.includes('type=pdf') && e.name.includes('status=unknown'))"
    )
    assert any("type=pdf" in url and "status=unknown" in url for url in seen)


def test_jobs_page_empty_state_and_error(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/admin/jobs*", _jobs_payload([]))

    page.goto(f"{r5_2_server}/v1/ui/jobs")

    expect(page.locator("#jobsEmpty")).to_have_text("No jobs yet.")
    expect(page.locator("#jobsBody tr")).to_have_count(0)

    page.unroute(f"{r5_2_server}/v1/admin/jobs*")
    page.route(f"{r5_2_server}/v1/admin/jobs*", lambda route: route.fulfill(status=500, json={"detail": "boom"}))
    page.locator("#refreshBtn").click()
    expect(page.locator("#messageArea")).to_be_visible()


def test_jobs_page_auto_refreshes_on_timer(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    calls: list[int] = []

    def handle(route):
        calls.append(1)
        route.fulfill(json=_jobs_payload([]))

    page.route(f"{r5_2_server}/v1/admin/jobs*", handle)
    page.clock.install()
    page.goto(f"{r5_2_server}/v1/ui/jobs")
    expect(page.locator("#jobsEmpty")).to_be_visible()
    before = len(calls)
    page.clock.run_for(16000)
    page.wait_for_timeout(300)
    assert len(calls) > before


def test_jobs_menu_item_is_for_master_only(page: Page, r5_2_server: str):
    virtual_key = _create_virtual_key(page, r5_2_server)
    _route_json(page, f"{r5_2_server}/v1/admin/jobs*", _jobs_payload([]))
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(f"{r5_2_server}/v1/ui/jobs")
    item = page.locator('[data-gateway-nav] a[data-nav-id="jobs"]')
    expect(item).to_have_text("Background jobs")
    expect(item).to_have_attribute("aria-current", "page")
    expect(item).to_have_attribute("href", "/v1/ui/jobs")

    page.context.clear_cookies()
    _login(page.context, r5_2_server, virtual_key)
    page.goto(f"{r5_2_server}/v1/ui/overview")
    expect(page.locator("[data-gateway-nav] .nav-button").first).to_be_visible()
    expect(page.locator('[data-gateway-nav] a[data-nav-id="jobs"]')).to_have_count(0)
    redirected = page.goto(f"{r5_2_server}/v1/ui/jobs")
    assert "access-denied" in page.url
    assert redirected is not None


def test_jobs_poll_time_in_russian(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.add_init_script("localStorage.setItem('llmgateway:locale', 'ru')")
    jobs = [
        {"id": "with-poll", "type": "video", "provider": "p", "gateway_model": "m",
         "owner": "master", "status": "completed", "created_at": "2026-07-01T08:00:00Z",
         "status_updated_at": "2026-07-01T08:30:00Z"},
        {"id": "without-poll", "type": "video", "provider": "p", "gateway_model": "m",
         "owner": "master", "status": "unknown", "created_at": "2026-07-01T08:00:00Z"},
    ]
    page.route(f"{r5_2_server}/v1/admin/jobs*", lambda route: route.fulfill(json=_jobs_payload(jobs)))
    page.goto(f"{r5_2_server}/v1/ui/jobs")
    expect(page.locator('#jobsBody tr', has_text='without-poll').locator('td').last).to_have_text('Нет данных об опросе')
    expect(page.locator('#jobsBody tr', has_text='with-poll').locator('td').last).to_contain_text('назад')
