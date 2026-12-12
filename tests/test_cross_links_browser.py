"""Browser tests UI-E: перекрёстные ссылки, состояние провайдеров и предупреждения на Обзоре,
кнопки снятия остывания/сброса предохранителя на «Сбоях моделей», повтор попыток при 404."""

from __future__ import annotations

import json
import pytest
from playwright.sync_api import Page, expect

from tests.test_playground_route_copy_browser import REQUEST_ID, _open_chat, _send
from tests.test_r5_2_ui_acceptance_browser import MASTER_KEY, _login, r5_2_server
from tests.test_request_trace_browser import ATTEMPTS, USAGE_RECORD

__all__ = ["r5_2_server"]
pytestmark = pytest.mark.browser


def _poll(getter, expected, timeout_ms: int = 5000) -> None:
    """Ждёт, пока значение станет ожидаемым (в этой версии playwright нет expect.poll)."""
    import time

    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        if getter() == expected:
            return
        time.sleep(0.05)
    assert getter() == expected


def _dashboard(role: str = "master", **totals) -> dict:
    return {
        "scope": {"role": role},
        "filters": {"bucket": "day"},
        "totals": {"requests": 10, "cost": 1.0, **totals},
        "series": {"usage": [{"time_period": "2026-07-19", "requests": 10, "cost": 1.0}]},
        "breakdowns": {
            "resolved_targets": [
                {"label": "openai / gpt-a", "provider": "openai", "model": "gpt-a", "requests": 5},
                {"label": "groq / llmgateway/fast", "provider": "groq", "model": "llmgateway/fast", "requests": 3},
            ],
            "providers": [{"label": "openai", "requests": 5}],
            "api_keys": [{"label": "7", "api_key_id": 7, "api_key_name": "Team", "requests": 4}],
        },
        "reliability": {"fallback": {}, "rejections": {}},
        "recent_records": [],
        "filter_options": {},
    }


def _row(provider, model, fingerprint, **extra) -> dict:
    return {
        "provider": provider, "model": model, "upstream_key_fingerprint": fingerprint,
        "health_status": "healthy", "cooldown_remaining_seconds": 0, "last_checked_at": None,
        "last_error": None, "requests_last_minute": 0, "requests_last_day": 1,
        "tokens_last_minute": 0, "tokens_last_day": 0, "observed_limits": {},
        "circuit_state": None, "circuit_open_remaining_seconds": 0, **extra,
    }


STATUS_ROWS = [
    _row("openai", "gpt-a", "fpA", cooldown_remaining_seconds=30, circuit_state="open",
         circuit_open_remaining_seconds=45, last_checked_at="2026-07-19T10:00:00+00:00",
         observed_limits={"rpm": {"limit": 100, "remaining": 5}}),
    _row("anthropic", "claude-b", "fpB", health_status="invalid"),
    _row("anthropic", "claude-c", "fpB", health_status="error"),
    _row("groq", "e", "fpC"),
]
PAUSES = [{"provider": "groq", "upstream_key_fingerprint": "fpC", "model": "e", "remaining_seconds": 60, "reason": "x"}]


def _quota_card(key_id: int, name: str, spent: float, limit: float | None, disabled: bool = False) -> dict:
    return {
        "key_id": key_id, "name": name, "disabled": disabled,
        "budget": {"spent_usd": spent, "reserved_usd": 0, "limit_usd": limit, "remaining_usd": None},
    }


def _mock_overview(
    page: Page, base: str, *, dashboard=None, rows=STATUS_ROWS, pauses=PAUSES, quota=None,
    status_code: int = 200, quota_status: int = 200,
) -> list[str]:
    requested: list[str] = []

    def fulfill(payload, code=200):
        def handler(route):
            requested.append(route.request.url)
            route.fulfill(status=code, json=payload if code == 200 else {"detail": "boom"})
        return handler

    page.route(f"{base}/v1/api/analytics-dashboard*", fulfill(dashboard or _dashboard()))
    page.route(f"{base}/health", lambda route: route.fulfill(json={"status": "ok", "phase": "ready"}))
    page.route(f"{base}/v1/models", fulfill({"data": [{"id": "llmgateway/fast"}]}))
    page.route(f"{base}/v1/api/upstream-status", fulfill({"rows": rows}, status_code))
    page.route(f"{base}/v1/admin/upstream-pauses", fulfill({"targets": [], "pauses": pauses}))
    page.route(f"{base}/v1/api/quota/keys", fulfill([] if quota is None else quota, quota_status))
    return requested


def _as_user(page: Page, base: str) -> None:
    page.route(
        f"{base}/auth/me",
        lambda route: route.fulfill(json={"role": "user", "key_id": 7, "name": "Team Backend"}),
    )


# ── Обзор: ссылки в разбивках ────────────────────────────────────────────────


def test_overview_breakdown_rows_link_to_cards_and_activity_for_master(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _mock_overview(page, r5_2_server)
    page.goto(f"{r5_2_server}/v1/ui/overview")

    body = page.locator("#topModelsBody")
    expect(body.locator('a[href="/v1/ui/provider?name=openai"]')).to_have_text("openai")
    # модель не из правил - Активность с фильтром, модель из правил - карточка модели
    expect(body.locator('a[href="/v1/ui/activity?provider=openai&model=gpt-a"]')).to_have_text("gpt-a")
    expect(body.locator('a[href="/v1/ui/model?name=llmgateway%2Ffast"]')).to_have_text("llmgateway/fast")
    expect(body.locator("tr").first).to_contain_text("openai / gpt-a")

    page.locator('#breakdownTabs [data-tab="providers"]').click()
    expect(body.locator('a[href="/v1/ui/provider?name=openai"]')).to_be_visible()

    page.locator('#breakdownTabs [data-tab="api_keys"]').click()
    expect(body.locator('a[href="/v1/ui/activity?key_id=7"]')).to_be_visible()
    expect(body.locator('a[href="/v1/ui/quota"]')).to_be_visible()
    expect(body.locator("tr").first).to_contain_text("Team")


def test_overview_user_has_no_card_links_no_provider_block_and_no_admin_requests(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _as_user(page, r5_2_server)
    requested = _mock_overview(
        page, r5_2_server,
        dashboard=_dashboard("user", cost_unavailable_requests=4,
                             cost_unavailable_models=[{"provider": "openai", "model": "gpt-a", "requests": 4}]),
        quota=[_quota_card(7, "Team Backend", 9.5, 10.0)],
    )
    page.goto(f"{r5_2_server}/v1/ui/overview")
    page.wait_for_function("window.gatewayAuth && window.gatewayAuth.state === 'user'")

    expect(page.locator("#topModelsBody")).to_contain_text("openai / gpt-a")
    expect(page.locator("#topModelsBody a")).to_have_count(0)
    expect(page.locator("#providerStatus")).to_be_hidden()
    # только предупреждение про свой ключ: без цены и без лимитов провайдеров
    expect(page.locator("#ovBanners .ov-banner")).to_have_count(1)
    banner = page.locator('#ovBanners [data-banner="budget"]')
    expect(banner).to_contain_text("Your key's budget is almost used up: 95% spent")
    expect(banner.locator('a[href="/v1/ui/my-key"]')).to_be_visible()
    assert not [url for url in requested if "upstream-status" in url or "upstream-pauses" in url or "/v1/models" in url]


# ── Обзор: состояние провайдеров ─────────────────────────────────────────────


def test_overview_provider_state_block_counts_circuits_and_links(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _mock_overview(page, r5_2_server)
    page.goto(f"{r5_2_server}/v1/ui/overview")

    block = page.locator("#providerStatus")
    expect(block).to_contain_text("Targets unavailable: 4 of 4.")
    expect(block).to_contain_text("Cooling down: 1; error: 1; paused: 1; key rejected: 1.")
    affected = block.locator('[data-provider-links="down"]')
    expect(affected.locator('a[href="/v1/ui/provider?name=anthropic"]')).to_have_text("anthropic (2)")
    expect(affected.locator('a[href="/v1/ui/provider?name=openai"]')).to_have_text("openai (1)")
    circuits = block.locator('[data-provider-links="circuit"]')
    expect(circuits.locator('a[href="/v1/ui/provider?name=openai"]')).to_contain_text("openai: open")
    expect(block.locator('a[href="/v1/ui/failures"]')).to_be_visible()


def test_overview_provider_state_says_so_when_all_up_empty_or_failed(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _mock_overview(page, r5_2_server, rows=[_row("groq", "e", "fpC")], pauses=[])
    page.goto(f"{r5_2_server}/v1/ui/overview")
    expect(page.locator('#providerStatus [data-provider-state="ok"]')).to_contain_text("No unavailable targets")
    expect(page.locator("#providerStatus")).to_contain_text("No open circuit breakers")

    _mock_overview(page, r5_2_server, rows=[], pauses=[])
    page.goto(f"{r5_2_server}/v1/ui/overview")
    expect(page.locator('#providerStatus [data-provider-state="empty"]')).to_contain_text("state is unknown")

    _mock_overview(page, r5_2_server, status_code=500)
    page.goto(f"{r5_2_server}/v1/ui/overview")
    expect(page.locator('#providerStatus [data-provider-state="error"]')).to_contain_text(
        "Provider state is unknown"
    )


# ── Обзор: баннеры ───────────────────────────────────────────────────────────


def test_overview_shows_all_three_warning_banners(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _mock_overview(
        page, r5_2_server,
        dashboard=_dashboard(
            cost_unavailable_requests=7,
            cost_unavailable_models=[
                {"provider": "openai", "model": "gpt-a", "requests": 5},
                {"provider": "groq", "model": "e", "requests": 2},
            ],
        ),
        quota=[
            _quota_card(7, "Team", 9.5, 10.0),
            _quota_card(8, "Spent", 12.0, 10.0),
            _quota_card(9, "Fine", 1.0, 10.0),
            _quota_card(10, "NoBudget", 100.0, None),
            _quota_card(11, "Off", 99.0, 10.0, disabled=True),
        ],
    )
    page.goto(f"{r5_2_server}/v1/ui/overview")

    cost = page.locator('#ovBanners [data-banner="cost"]')
    expect(cost).to_contain_text("Requests to models without a price in this period: 7")
    expect(cost).to_contain_text("openai / gpt-a (5)")
    expect(cost).to_contain_text("budgets are counted incorrectly")
    expect(cost.locator('a[href="/v1/ui/pricing"]')).to_be_visible()

    budget = page.locator('#ovBanners [data-banner="budget"]')
    expect(budget).to_contain_text("Spent (used up)")
    expect(budget).to_contain_text("Team (95%)")
    expect(budget).not_to_contain_text("Fine")
    expect(budget).not_to_contain_text("NoBudget")
    expect(budget).not_to_contain_text("Off")
    expect(budget.locator('a[href="/v1/ui/quota"]')).to_be_visible()

    limit = page.locator('#ovBanners [data-banner="limit"]')
    expect(limit.locator('a[href="/v1/ui/provider?name=openai"]')).to_have_text("openai, rpm: 5 of 100 left")


def test_overview_has_no_banners_without_data_and_shows_load_errors(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    # A provider window that already rolled over keeps a stale "remaining": no banner.
    stale = _row("openai", "gpt-a", "fpA",
                 observed_limits={"rpm": {"limit": 100, "remaining": 1, "reset_in_seconds": -5.0}})
    _mock_overview(page, r5_2_server, rows=[_row("groq", "e", "fpC"), stale], pauses=[],
                   quota=[_quota_card(7, "Team", 1.0, 10.0)])
    page.goto(f"{r5_2_server}/v1/ui/overview")
    expect(page.locator("#kpiRequests")).to_have_text("10")
    expect(page.locator("#providerStatus")).to_contain_text("No unavailable targets")
    expect(page.locator("#ovBanners .ov-banner")).to_have_count(0)

    _mock_overview(page, r5_2_server, quota_status=500)
    page.goto(f"{r5_2_server}/v1/ui/overview")
    expect(page.locator('#ovBanners [data-banner="error-quota"]')).to_contain_text("Could not load key quota data")


# ── Сейчас на сервере ────────────────────────────────────────────────────────


def test_live_targets_link_to_provider_and_gateway_model_without_breaking_chart_click(
    page: Page, r5_2_server: str,
):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.route(f"{r5_2_server}/v1/api/analytics-dashboard*", lambda route: route.fulfill(json=_dashboard()))
    page.route(f"{r5_2_server}/v1/api/usage-records*", lambda route: route.fulfill(json={"records": []}))
    page.route(f"{r5_2_server}/v1/models", lambda route: route.fulfill(json={"data": [{"id": "llmgateway/fast"}]}))
    page.route(f"{r5_2_server}/v1/api/upstream-status", lambda route: route.fulfill(json={"rows": [
        _row("openai", "llmgateway/fast", "fpA1234", requests_last_day=5),
        _row("groq", "plain-model", "fpC5678", requests_last_day=2),
    ]}))

    page.goto(f"{r5_2_server}/v1/ui/live")

    rows = page.locator("#targetsBody tr")
    expect(rows).to_have_count(2)
    first = rows.nth(0)
    expect(first.locator('[data-target-links] a[href="/v1/ui/provider?name=openai"]')).to_be_visible()
    expect(first.locator('[data-target-links] a[href="/v1/ui/model?name=llmgateway%2Ffast"]')).to_be_visible()
    second = rows.nth(1)
    expect(second.locator('[data-target-links] a[href="/v1/ui/provider?name=groq"]')).to_be_visible()
    expect(second.locator('a[href^="/v1/ui/model"]')).to_have_count(0)

    first.locator("button.rp-target-btn").click()
    expect(page.locator("#modelDetail")).to_be_visible()


def test_live_does_not_refetch_gateway_models_after_a_failed_load(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    model_calls: list[str] = []

    def models(route):
        model_calls.append(route.request.url)
        route.fulfill(status=500, json={"detail": "boom"})

    page.route(f"{r5_2_server}/v1/api/analytics-dashboard*", lambda route: route.fulfill(json=_dashboard()))
    page.route(f"{r5_2_server}/v1/api/usage-records*", lambda route: route.fulfill(json={"records": []}))
    page.route(f"{r5_2_server}/v1/models", models)
    page.route(f"{r5_2_server}/v1/api/upstream-status", lambda route: route.fulfill(json={"rows": [
        _row("openai", "llmgateway/fast", "fpA1234", requests_last_day=5),
    ]}))

    page.goto(f"{r5_2_server}/v1/ui/live")
    expect(page.locator("#targetsBody tr")).to_have_count(1)
    page.wait_for_timeout(300)
    page.locator("#refreshBtn").click()
    page.wait_for_timeout(500)
    page.locator("#refreshBtn").click()
    page.wait_for_timeout(500)
    assert len(model_calls) == 1


# ── Сбои моделей ─────────────────────────────────────────────────────────────

RELIABILITY = [{
    "provider": "openai", "model": "gpt-a", "upstream_key_fingerprint": "fpA", "success_rate": 40,
    "errors": 6, "attempts": 10, "top_error_type": "circuit_open", "avg_duration_ms": 100, "operation": "chat",
}]


def _mock_failures(page: Page, base: str) -> dict[str, list]:
    posts: dict[str, list] = {"clear": [], "reset": []}
    page.route(f"{base}/v1/api/upstream-status", lambda route: route.fulfill(json={"rows": STATUS_ROWS}))
    page.route(f"{base}/v1/admin/upstream-pauses", lambda route: route.fulfill(json={"targets": [], "pauses": []}))
    page.route(f"{base}/v1/api/analytics-dashboard*", lambda route: route.fulfill(json={
        "filters": {"bucket": "hour"}, "totals": {}, "series": {"usage": []},
        "breakdowns": {"providers": [], "resolved_targets": [], "api_keys": [], "x_titles": []},
        "reliability": {"fallback": {"upstream": RELIABILITY}, "rejections": {}},
        "recent_records": [], "filter_options": {},
    }))
    page.route(f"{base}/v1/api/fallback-records*", lambda route: route.fulfill(json={"records": [], "total_records": 0}))

    def clear(route):
        posts["clear"].append(json.loads(route.request.post_data))
        route.fulfill(json={"cleared": 1})

    def reset(route):
        posts["reset"].append(route.request.url)
        route.fulfill(json={"provider": "openai", "state": "closed"})

    page.route(f"{base}/v1/admin/upstream-cooldowns/clear", clear)
    page.route(f"{base}/v1/admin/providers/*/circuit/reset", reset)
    return posts


def test_failures_rows_link_to_provider_card(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _mock_failures(page, r5_2_server)
    page.goto(f"{r5_2_server}/v1/ui/failures")

    expect(page.locator('#downList a[href="/v1/ui/provider?name=openai"]')).to_be_visible()
    expect(page.locator('#downList a[href="/v1/ui/provider?name=anthropic"]').first).to_be_visible()
    expect(page.locator('#reliabilityBody a[href="/v1/ui/provider?name=openai"]')).to_be_visible()


def test_failures_clear_cooldown_asks_for_confirmation_and_posts_target(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    posts = _mock_failures(page, r5_2_server)
    page.goto(f"{r5_2_server}/v1/ui/failures")

    cooling = page.locator("#downList article", has_text="gpt-a")
    # у записей без остывания кнопки нет
    expect(page.locator("#downList button", has_text="Clear cooldown")).to_have_count(1)

    cooling.get_by_role("button", name="Clear cooldown").click()
    expect(page.locator("#confirmOverlay")).to_be_visible()
    expect(page.locator("#confirmText")).to_contain_text("gpt-a")
    page.locator("#confirmOverlay [data-dialog-close]").click()
    expect(page.locator("#confirmOverlay")).to_be_hidden()
    assert posts["clear"] == []

    cooling.get_by_role("button", name="Clear cooldown").click()
    page.locator("#confirmOk").click()
    expect(page.locator("#confirmOverlay")).to_be_hidden()
    _poll(lambda: posts["clear"], [{"provider": "openai", "key_fingerprint": "fpA", "model": "gpt-a"}])


def test_failures_reset_circuit_from_down_card_and_reliability_row(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    posts = _mock_failures(page, r5_2_server)
    page.goto(f"{r5_2_server}/v1/ui/failures")

    card_button = page.locator("#downList").get_by_role("button", name="Reset circuit breaker")
    expect(card_button).to_have_count(1)  # только у цели провайдера с открытым предохранителем
    card_button.click()
    expect(page.locator("#confirmText")).to_contain_text("openai")
    page.locator("#confirmOk").click()
    _poll(lambda: len(posts["reset"]), 1)
    assert posts["reset"][0].endswith("/v1/admin/providers/openai/circuit/reset")

    row_button = page.locator("#reliabilityBody").get_by_role("button", name="Reset circuit breaker")
    expect(row_button).to_have_count(1)  # причина circuit_open
    row_button.click()
    page.locator("#confirmOk").click()
    _poll(lambda: len(posts["reset"]), 2)


# ── Тарифы и API-ключи ───────────────────────────────────────────────────────


def test_pricing_rows_link_to_provider_card(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.goto(f"{r5_2_server}/v1/ui/pricing")
    expect(page.locator('#pricingTableBody a[href="/v1/ui/provider?name=primary"]').first).to_be_visible()


def test_api_keys_rows_link_to_activity_and_quota(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.route(f"{r5_2_server}/v1/models", lambda route: route.fulfill(json={"data": []}))
    page.route(f"{r5_2_server}/v1/admin/api-keys", lambda route: route.fulfill(json={"keys": [{
        "id": 12, "name": "team-key", "api_key": "lgk_test", "budget_usd": 10.0, "spent_usd": 0.01,
        "rpm": None, "tpm": None, "allowed_models": [], "disabled": False, "metadata": {},
        "created_at": "2026-04-24T01:00:00", "last_used_at": "2026-04-24T02:00:00",
    }]}))
    page.goto(f"{r5_2_server}/v1/ui/api-keys")

    row = page.locator('#keysArea tr[data-key-id="12"]')
    expect(row.locator('a[href="/v1/ui/activity?key_id=12"]')).to_be_visible()
    expect(row.locator('a[href="/v1/ui/quota"]')).to_be_visible()


# ── Повтор /attempts при 404 ─────────────────────────────────────────────────


def _flaky_attempts(not_found_times: int):
    calls = {"count": 0}

    def handler(route):
        calls["count"] += 1
        if calls["count"] <= not_found_times:
            route.fulfill(status=404, json={"detail": "not found"})
        else:
            route.fulfill(json={**ATTEMPTS, "request_id": REQUEST_ID})

    return calls, handler


def test_playground_retries_attempts_on_404_until_they_are_written(page: Page, r5_2_server: str):
    calls, handler = _flaky_attempts(2)
    _open_chat(page, r5_2_server, handler)
    _send(page)
    info = page.locator('[data-info-for="chat"]')
    expect(info.locator(".route-attempts li")).to_have_count(2)
    assert calls["count"] == 3


def test_playground_gives_up_after_bounded_retries_on_404(page: Page, r5_2_server: str):
    calls, handler = _flaky_attempts(100)
    _open_chat(page, r5_2_server, handler)
    _send(page)
    expect(page.locator('[data-info-for="chat"] [data-route-for="chat"]')).to_have_attribute(
        "data-state", "empty", timeout=10000,
    )
    assert calls["count"] == 4  # первый запрос и три повтора


def test_playground_does_not_retry_other_errors(page: Page, r5_2_server: str):
    calls = {"count": 0}

    def handler(route):
        calls["count"] += 1
        route.fulfill(status=500, json={"detail": "boom"})

    _open_chat(page, r5_2_server, handler)
    _send(page)
    expect(page.locator('[data-info-for="chat"] [data-route-for="chat"]')).to_have_attribute("data-state", "error")
    assert calls["count"] == 1


def test_request_drawer_retries_attempts_on_404(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.route(
        f"{r5_2_server}/v1/api/usage-records*",
        lambda route: route.fulfill(json={"records": [USAGE_RECORD], "total_records": 1}),
    )
    page.route(f"{r5_2_server}/v1/admin/api-keys*", lambda route: route.fulfill(json={"keys": []}))
    calls, handler = _flaky_attempts(2)
    page.route(f"{r5_2_server}/v1/api/requests/*/attempts", handler)

    page.goto(f"{r5_2_server}/v1/ui/activity")
    page.locator("#actTableBody tr").first.click()

    expect(page.locator(".req-drawer-overlay .req-attempt")).to_have_count(2)
    assert calls["count"] == 3


def test_overview_groups_load_errors_without_hiding_health_warnings(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    dashboard = _dashboard()
    dashboard['reliability']['fallback']['error_providers'] = [{'label': 'provider', 'errors': 3}]
    _mock_overview(page, r5_2_server, dashboard=dashboard, status_code=500, quota_status=500)
    page.goto(f'{r5_2_server}/v1/ui/overview')
    errors = page.locator('#ovBanners [data-banner="load-errors"]')
    expect(errors).to_be_visible()
    expect(errors.locator('summary')).to_contain_text('2')
    expect(page.locator('#ovBanners [data-banner="repeated-errors"]')).to_be_visible()
    errors.locator('summary').click()
    expect(errors.locator('[data-banner="error-quota"]')).to_be_visible()
    expect(errors.locator('[data-banner="error-status"]')).to_be_visible()
    page.locator('#refreshBtn').click()
    expect(page.locator('#ovBanners [data-banner="load-errors"]')).to_have_count(1)
    expect(errors).to_have_attribute("open", "")


def test_overview_groups_analytics_error_with_http_code_and_detail(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _mock_overview(page, r5_2_server, quota_status=500)
    page.route(f'{r5_2_server}/v1/api/analytics-dashboard*',
               lambda route: route.fulfill(status=503, json={'detail': 'analytics unavailable'}))
    page.goto(f'{r5_2_server}/v1/ui/overview')
    errors = page.locator('#ovBanners [data-banner="load-errors"]')
    expect(errors).to_be_visible()
    errors.locator('summary').click()
    analytics = errors.locator('[data-banner="error-analytics"]')
    expect(analytics).to_contain_text('HTTP 503')
    expect(analytics).to_contain_text('analytics unavailable')
