"""Browser tests for the provider and model card pages (/v1/ui/provider, /v1/ui/model).

The card APIs are covered in tests/test_entity_cards.py; here the pages draw
mocked answers, ask before dangerous buttons and report API errors.
"""

from __future__ import annotations

import json
from datetime import datetime, UTC

import pytest
from playwright.sync_api import Page, expect

from tests.test_r5_2_ui_acceptance_browser import (
    MASTER_KEY,
    _assert_axe_no_high_impact,
    _login,
    r5_2_server,
)

__all__ = ["r5_2_server"]
pytestmark = pytest.mark.browser

FP = "aaaa1111bbbb2222"


def _key_state(**overrides) -> dict:
    state = {
        "fingerprint": FP, "health_status": "healthy", "cooldown_remaining_seconds": 0.0,
        "cooldown_escalation_level": 0, "last_error": None, "last_checked_at": None,
        "penalty_score": 0.0, "requests_last_minute": 0, "requests_last_day": 0,
        "tokens_last_day": 0, "observed_limits": {}, "paused": None, "blocked_reasons": [],
    }
    state.update(overrides)
    return state


def _cooling_key() -> dict:
    return _key_state(
        cooldown_remaining_seconds=75.0, blocked_reasons=["cooldown"], last_error="429 Too Many Requests",
        observed_limits={"rpm": {"limit": 10, "remaining": 0}},
    )


def _period(**overrides) -> dict:
    period = {
        "range": "24h",
        "usage": {"requests": 42, "cost": 1.5, "avg_duration_ms": 900},
        "attempts": {"attempts": 50, "errors": 5, "max_duration_ms": 4000},
        "requests": {"total": 42, "rescued": 3, "failed": 1},
        "error_types": [],
        "upstream": [{
            "provider": "primary", "model": "m1", "upstream_key_fingerprint": FP, "attempts": 50,
            "successes": 45, "errors": 5, "success_rate": 90.0, "avg_duration_ms": 900,
            "max_duration_ms": 4000, "top_error_type": "http_429",
        }],
    }
    period.update(overrides)
    return period


LATENCY = {
    "provider": "primary", "model": "m1", "ttft_ms": 320.0, "ttft_ready": True,
    "ms_per_token": 12.0, "ms_per_token_ready": True, "success_rate": 0.9, "success_rate_ready": True,
}


def _provider_card(**overrides) -> dict:
    card = {
        "provider": "primary", "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "base_url": "https://api.example.com/v1", "type": "openai", "proxy_configured": False,
            "cost_currency": "USD", "routing": {"strategy": "round-robin"}, "upstream_limits": {"rpm": 60},
            "circuit_breaker": {"failure_threshold": 3}, "custom_header_names": ["X-Team"],
            "key_pools": {"extra": {"strategy": "priority", "keys": 2}}, "subscription_quota_kind": None,
        },
        "keys": [{"fingerprint": FP, "pool": None, "id": None, "enabled": True, "priority": None}],
        "circuit_breaker": {
            "state": "open", "open_remaining_seconds": 20.0, "recent_failures": 3, "failure_threshold": 3,
            "window_seconds": 60, "open_seconds": 30, "opened_count": 2, "last_opened_at": None,
            "last_failure": "connection refused",
        },
        "models": [{
            "model": "m1", "configured_limits": {"rpm": 10}, "price": {"input_rate": 1.0, "output_rate": 2.0, "cached_input_rate": None},
            "runtime_cost_free": False, "keys": [_cooling_key()], "latency": LATENCY,
            "learned_output_token_cap": 4096, "forced_tool_choice_unsupported": True, "used_in": [],
        }, {
            "model": "m2", "configured_limits": None, "price": None, "runtime_cost_free": False,
            "keys": [_key_state()], "latency": None, "learned_output_token_cap": None,
            "forced_tool_choice_unsupported": False, "used_in": [],
        }],
        "unavailable_targets": [], "pauses": [],
        "used_in": [{"kind": "fallback", "section": None, "gateway_model": "vendor/chat", "role": "target", "position": 1, "model": "m1"}],
        "period": _period(),
    }
    card.update(overrides)
    return card


def _target(position: int, provider: str, model: str, **overrides) -> dict:
    target = {
        "role": "target", "position": position, "provider": provider, "model": model,
        "upstream_key_pool": None, "retry_count": None, "retry_delay": None, "configured": True,
        "available": True, "unavailable_reasons": [], "keys": [_key_state()], "penalty_score": 0.0,
        "circuit_breaker": None, "latency": None, "price": None, "runtime_cost_free": False,
        "requests_last_hour": 7, "learned_output_token_cap": None, "forced_tool_choice_unsupported": False,
    }
    target.update(overrides)
    return target


def _model_card(strategy: str = "ordered", **overrides) -> dict:
    targets = [
        _target(1, "primary", "m1", available=False, unavailable_reasons=["cooldown"], keys=[_cooling_key()]),
        _target(2, "backup", "m2"),
    ]
    preview = {
        "strategy": strategy, "rotate_models": False, "dynamic_penalty": False,
        "assumed_prompt_tokens": 1000 if strategy == "cheapest" else None,
        "random": strategy == "p2c", "depends_on_client_key": strategy == "lkgp",
        "orders": [{"kind": "any", "positions": [1, 2], "first_available": 2}],
        "first_probabilities": None, "p2c_scores": None, "error": None,
    }
    if strategy == "p2c":
        preview["orders"] = []
        preview["first_probabilities"] = {"streaming": {"1": 0.0, "2": 1.0}, "non_streaming": {"1": 0.0, "2": 1.0}}
        scores = [{"position": 1, "estimate": None, "success_rate": None, "score": None},
                  {"position": 2, "estimate": 100.0, "success_rate": 1.0, "score": 100.0}]
        preview["p2c_scores"] = {"streaming": scores, "non_streaming": scores}
    card = {
        "gateway_model": "vendor/chat", "kind": "fallback", "section": None,
        "generated_at": datetime.now(UTC).isoformat(),
        "settings": {"strategy": strategy, "rotate_models": False, "max_total_attempts": 4},
        "targets": targets, "router_targets": None, "route_preview": preview, "period": _period(),
    }
    card.update(overrides)
    return card


def _topology() -> dict:
    return {
        "nodes": [
            {"id": "gateway", "type": "central", "label": "LLM Gateway", "data": {}},
            {"id": "model:vendor/chat", "type": "model", "label": "vendor/chat", "data": {"active": 0}},
            {"id": "provider:primary", "type": "provider", "label": "primary", "data": {"health": "ok"}},
            {"id": "provider:backup", "type": "provider", "label": "backup", "data": {"health": "error"}},
        ],
        "edges": [
            {"id": "model:vendor/chat->provider:primary", "source": "model:vendor/chat", "target": "provider:primary",
             "type": "fallback", "animated": False, "data": {"priority": 1}},
            {"id": "model:vendor/chat->provider:backup", "source": "model:vendor/chat", "target": "provider:backup",
             "type": "fallback", "animated": False, "data": {"priority": 2}},
        ],
    }


def _route_json(page: Page, url_pattern: str, payload, status: int = 200) -> None:
    page.route(url_pattern, lambda route: route.fulfill(status=status, json=payload))


def test_provider_card_shows_state_and_never_the_secret(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/admin/providers/primary/card*", _provider_card())

    page.goto(f"{r5_2_server}/v1/ui/provider?name=primary")

    expect(page.locator("#cardTitle")).to_have_text("Provider: primary")
    expect(page.locator("#kpiRequests [data-kpi-value]")).to_have_text("42")
    expect(page.locator("#kpiErrors [data-kpi-note]")).to_contain_text("50 attempts")
    expect(page.locator("#configFacts")).to_contain_text("https://api.example.com/v1")
    expect(page.locator("#keysBody")).to_contain_text(FP)
    expect(page.locator("#circuitPanel")).to_be_visible()
    expect(page.locator("#circuitFacts")).to_contain_text("open")
    expect(page.locator("#modelsBody tr")).to_have_count(2)
    expect(page.locator("#modelsBody tr").first).to_contain_text("cooling down")
    expect(page.locator("#modelsBody tr").first).to_contain_text("learned output cap: 4,096 tokens")
    expect(page.locator("#modelsBody tr").first).to_contain_text("config: rpm 10")
    expect(page.locator("#usedInBody a")).to_have_attribute("href", "/v1/ui/model?name=vendor%2Fchat")
    expect(page.locator("#upstreamBody")).to_contain_text("http_429")
    expect(page.get_by_role("link", name="Requests in Activity")).to_have_attribute(
        "href", "/v1/ui/activity?provider=primary"
    )
    _assert_axe_no_high_impact(page, "main")


def test_provider_card_hides_the_circuit_panel_without_a_breaker(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/admin/providers/primary/card*", _provider_card(circuit_breaker=None))

    page.goto(f"{r5_2_server}/v1/ui/provider?name=primary")

    expect(page.locator("#modelsBody tr")).to_have_count(2)
    expect(page.locator("#circuitPanel")).to_be_hidden()


def test_provider_test_button_asks_first_and_shows_the_result(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/admin/providers/primary/card*", _provider_card())
    sent: list[dict] = []

    def fulfill_test(route):
        sent.append(json.loads(route.request.post_data))
        route.fulfill(json={
            "ok": True, "status_code": 200, "latency_ms": 640, "error": None, "models": None, "reply_preview": "pong",
        })

    page.route(f"{r5_2_server}/v1/admin/provider-test", fulfill_test)
    page.goto(f"{r5_2_server}/v1/ui/provider?name=primary")
    first_row = page.locator("#modelsBody tr").first

    first_row.get_by_role("button", name="Test").click()
    dialog = page.locator(".ec-modal")
    expect(dialog).to_contain_text("Tokens will be spent")
    dialog.get_by_role("button", name="Cancel").click()
    assert sent == []

    first_row.get_by_role("button", name="Test").click()
    page.locator(".ec-modal").get_by_role("button", name="Confirm").click()

    expect(page.locator("#modelsBody tr").first.locator(".ec-test-result")).to_contain_text("works")
    expect(page.locator("#modelsBody tr").first.locator(".ec-test-result")).to_contain_text("reply: pong")
    assert sent == [{"provider": "primary", "model": "m1", "mode": "chat"}]


def test_provider_card_actions_post_only_after_confirmation(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/admin/providers/primary/card*", _provider_card())
    posts: list[tuple[str, dict]] = []

    def record(route):
        posts.append((route.request.url.removeprefix(r5_2_server), json.loads(route.request.post_data or "{}")))
        route.fulfill(json={"ok": True, "cleared": 1})

    page.route(f"{r5_2_server}/v1/admin/providers/primary/circuit/reset", record)
    page.route(f"{r5_2_server}/v1/admin/upstream-cooldowns/clear", record)
    page.goto(f"{r5_2_server}/v1/ui/provider?name=primary")

    page.get_by_role("button", name="Reset circuit breaker").click()
    page.locator(".ec-modal").get_by_role("button", name="Cancel").click()
    assert posts == []
    page.get_by_role("button", name="Reset circuit breaker").click()
    page.locator(".ec-modal").get_by_role("button", name="Confirm").click()
    expect(page.locator(".ec-modal")).to_be_hidden()

    page.locator("#modelsBody tr").first.get_by_role("button", name="Clear cooldown").click()
    page.locator(".ec-modal").get_by_role("button", name="Confirm").click()
    expect(page.locator(".ec-modal")).to_be_hidden()

    assert posts == [
        ("/v1/admin/providers/primary/circuit/reset", {}),
        ("/v1/admin/upstream-cooldowns/clear", {"provider": "primary", "key_fingerprint": FP, "model": "m1"}),
    ]


def test_provider_card_reports_an_api_error(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/admin/providers/nope/card*", {"detail": "Provider 'nope' is not configured."}, 404)

    page.goto(f"{r5_2_server}/v1/ui/provider?name=nope")

    expect(page.locator("#messageArea")).to_be_visible()
    expect(page.locator("#messageDetail")).to_contain_text("Provider 'nope' is not configured.")
    expect(page.locator("#modelsBody tr")).to_have_count(0)


def test_model_card_explains_the_route_and_draws_the_graph(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    requested: list[str] = []

    def fulfill_card(route):
        requested.append(route.request.url.removeprefix(r5_2_server))
        route.fulfill(json=_model_card())

    page.route(f"{r5_2_server}/v1/admin/models/**", fulfill_card)
    _route_json(page, f"{r5_2_server}/v1/topology", _topology())

    page.goto(f"{r5_2_server}/v1/ui/model?name=vendor%2Fchat")

    expect(page.locator("#cardTitle")).to_have_text("Model: vendor/chat")
    # Rows come from the card response, so the request has been seen by now.
    expect(page.locator("#targetsBody tr")).to_have_count(2)
    assert requested[0].startswith("/v1/admin/models/vendor/chat/card")
    expect(page.locator("#targetsBody tr").first).to_contain_text("cooling down")
    expect(page.locator("#previewBody")).to_contain_text("Strategy ordered")
    expect(page.locator("#previewBody li[data-first]")).to_contain_text("m2")
    expect(page.locator("#previewBody li[data-first]")).to_contain_text("goes first now")
    expect(page.locator("#previewBody li").first).to_contain_text("skipped")
    expect(page.locator("#graphPanel")).to_be_visible()
    expect(page.locator("#graphMount .react-flow__node")).to_have_count(4)
    expect(page.locator("#targetsBody tr").first.get_by_role("link", name="Provider")).to_have_attribute(
        "href", "/v1/ui/provider?name=primary"
    )
    expect(page.locator("#targetsBody tr").first.get_by_role("link", name="Requests")).to_have_attribute(
        "href", "/v1/ui/activity?provider=primary&model=m1"
    )
    expect(page.get_by_role("link", name="Open in editor")).to_have_attribute("href", "/v1/ui/rules-editor")
    _assert_axe_no_high_impact(page, "main")


def test_model_card_offers_circuit_reset_in_half_open_and_notes_local_limits(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    breaker = {"state": "half_open", "open_remaining_seconds": 0.0, "recent_failures": 0}
    card = _model_card()
    card["targets"][0]["circuit_breaker"] = breaker
    card["targets"][1]["circuit_breaker"] = {**breaker, "state": "closed"}
    _route_json(page, f"{r5_2_server}/v1/admin/models/**", card)
    _route_json(page, f"{r5_2_server}/v1/topology", _topology())

    page.goto(f"{r5_2_server}/v1/ui/model?name=vendor%2Fchat")

    rows = page.locator("#targetsBody tr")
    expect(rows.first.get_by_role("button", name="Reset circuit breaker")).to_have_count(1)
    expect(rows.nth(1).get_by_role("button", name="Reset circuit breaker")).to_have_count(0)
    expect(page.locator("#previewBody")).to_contain_text("local request limits")


def test_model_card_p2c_says_the_first_target_is_random(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/admin/models/**", _model_card("p2c"))
    _route_json(page, f"{r5_2_server}/v1/topology", _topology())

    page.goto(f"{r5_2_server}/v1/ui/model?name=vendor%2Fchat")

    expect(page.locator("#previewBody")).to_contain_text("the first target is random")
    expect(page.locator("#previewBody")).to_contain_text("chance to be first 100%")


def test_model_card_clear_cooldown_confirms_then_posts(page: Page, r5_2_server: str):
    _login(page.context, r5_2_server, MASTER_KEY)
    _route_json(page, f"{r5_2_server}/v1/admin/models/**", _model_card())
    _route_json(page, f"{r5_2_server}/v1/topology", {"nodes": [], "edges": []})
    posts: list[dict] = []

    def record(route):
        posts.append(json.loads(route.request.post_data))
        route.fulfill(json={"cleared": 1})

    page.route(f"{r5_2_server}/v1/admin/upstream-cooldowns/clear", record)
    page.goto(f"{r5_2_server}/v1/ui/model?name=vendor%2Fchat")
    expect(page.locator("#graphPanel")).to_be_hidden()

    page.locator("#targetsBody tr").first.get_by_role("button", name="Clear cooldown").click()
    page.locator(".ec-modal").get_by_role("button", name="Confirm").click()

    expect(page.locator(".ec-modal")).to_be_hidden()
    assert posts == [{"provider": "primary", "key_fingerprint": FP, "model": "m1"}]


def _create_virtual_key(context, base_url: str) -> str:
    # POST по сессии требует Origin своего сайта (CSRF-проверка), поэтому шлём его явно
    _login(context, base_url, MASTER_KEY)
    response = context.request.post(
        f"{base_url}/v1/admin/api-keys",
        data={"name": "entity-cards-browser-user"},
        headers={"Origin": base_url},
    )
    assert response.status == 201, response.text()
    return str(response.json()["api_key"])


def test_card_pages_are_closed_to_a_virtual_key(page: Page, r5_2_server: str):
    virtual_key = _create_virtual_key(page.context, r5_2_server)
    _login(page.context, r5_2_server, virtual_key)

    page.goto(f"{r5_2_server}/v1/ui/provider?name=primary")
    assert "/v1/ui/access-denied" in page.url
    page.goto(f"{r5_2_server}/v1/ui/model?name=vendor%2Fchat")
    assert "/v1/ui/access-denied" in page.url
