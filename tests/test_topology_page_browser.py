"""Браузерные тесты страницы /v1/ui/topology и вкладки Topology на устаревшей странице usage-stats."""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect

from tests.test_quota_jobs_browser import _create_virtual_key
from tests.test_r5_2_ui_acceptance_browser import MASTER_KEY, _login, r5_2_server
from tests.test_report_pages_browser import _dashboard, _route_json

__all__ = ["r5_2_server"]
pytestmark = pytest.mark.browser


def _graph() -> dict:
    return {
        "nodes": [
            {"id": "gateway", "type": "central", "label": "LLM Gateway", "data": {}, "position": {"x": 0, "y": 0}},
            {
                "id": "provider:groq", "type": "provider", "label": "groq",
                "data": {
                    "health": "ok", "configured": True, "active_requests": 0, "penalty": 0.0,
                    "models": ["llama-70b"], "circuit_breaker": None,
                },
                "position": {"x": 600, "y": 0},
            },
            {
                "id": "model:smart", "type": "model", "label": "smart",
                "data": {
                    "active_requests": 0, "max_total_attempts": 2, "flags": {},
                    "chain": [{"priority": 1, "provider": "groq", "model": "llama-70b"}],
                },
                "position": {"x": 300, "y": 0},
            },
        ],
        "edges": [
            {"id": "e1", "source": "gateway", "target": "model:smart", "type": "alias", "data": {}},
            {"id": "e2", "source": "model:smart", "target": "provider:groq", "type": "fallback",
             "data": {"priority": 1, "steps": [1]}},
        ],
    }


def _route_topology(page: Page, base_url: str) -> list[str]:
    calls: list[str] = []

    def handle(route):
        calls.append(route.request.url)
        route.fulfill(json=_graph())

    page.route(f"{base_url}/v1/topology", handle)
    return calls


def test_topology_page_draws_graph_and_links_to_cards(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    calls = _route_topology(page, r5_2_server)
    page.set_viewport_size({"width": 1440, "height": 900})

    page.goto(f"{r5_2_server}/v1/ui/topology")

    nav_item = page.locator('[data-gateway-nav] a[data-nav-id="topology"]')
    expect(nav_item).to_have_text("Topology")
    expect(nav_item).to_have_attribute("aria-current", "page")
    expect(page.locator(".react-flow__node")).to_have_count(3)
    assert page.locator("#topology-container").bounding_box()["height"] >= 600

    page.locator('.react-flow__node[data-id="provider:groq"]').click()
    detail = page.locator(".topology-detail")
    expect(detail).to_be_visible()
    expect(detail.get_by_role("link", name="Provider card")).to_have_attribute(
        "href", "/v1/ui/provider?name=groq"
    )

    page.locator('.react-flow__node[data-id="model:smart"]').click()
    expect(detail.get_by_role("link", name="Model card")).to_have_attribute(
        "href", "/v1/ui/model?name=smart"
    )

    page.uncheck("#topologyAutoRefresh")
    before = len(calls)
    page.click("#topologyRefreshButton")
    for _ in range(20):
        if len(calls) > before:
            break
        page.wait_for_timeout(100)
    assert len(calls) == before + 1
    page.set_viewport_size({"width": 320, "height": 800})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    expect(page.locator(".react-flow__node")).to_have_count(3)


def test_topology_page_shows_error_when_graph_request_fails(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    page.route(f"{r5_2_server}/v1/topology", lambda route: route.fulfill(status=500, json={"detail": "boom"}))

    page.goto(f"{r5_2_server}/v1/ui/topology")

    expect(page.locator("#topology-container .topology-error [role=alert]")).to_be_visible()
    expect(page.locator(".react-flow__node")).to_have_count(0)


def test_topology_page_is_master_only(page: Page, r5_2_server: str):
    virtual_key = _create_virtual_key(page, r5_2_server)
    page.context.clear_cookies()
    _login(page.context, r5_2_server, virtual_key)

    page.goto(f"{r5_2_server}/v1/ui/topology")

    assert "access-denied" in page.url


def test_legacy_usage_stats_topology_tab_still_draws_graph(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/api/analytics-dashboard*", _dashboard())
    _route_topology(page, r5_2_server)

    page.goto(f"{r5_2_server}/v1/ui/usage-stats")
    page.locator('[data-tab="topology"]').click()

    expect(page.locator("#topologyTabContent .react-flow__node")).to_have_count(3)
    page.locator('#topologyTabContent .react-flow__node[data-id="provider:groq"]').click()
    expect(page.locator(".topology-detail").get_by_role("link", name="Provider card")).to_have_attribute(
        "href", "/v1/ui/provider?name=groq"
    )
