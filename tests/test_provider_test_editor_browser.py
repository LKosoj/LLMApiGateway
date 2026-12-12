"""Браузерные тесты кнопок проверки провайдера в редакторе правил."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, expect

from tests.test_r5_2_ui_acceptance_browser import MASTER_KEY, _login, r5_2_server

__all__ = ["r5_2_server"]
pytestmark = pytest.mark.browser

TEST_URL = "**/v1/admin/provider-test"


def _open_provider_card(page: Page, base_url: str) -> Page:
    _login(page.context, base_url, MASTER_KEY)
    page.goto(f"{base_url}/v1/ui/rules-editor")
    expect(page.locator("#saveButton")).to_be_enabled()
    page.locator('[data-entity-target="providers"]').click()
    card = page.locator("#providersList .provider-card").first
    expect(card).to_be_visible()
    if "collapsed" in (card.get_attribute("class") or "").split():
        card.locator(".accordion-toggle").click()
    return page


def _mock(page: Page, payload: dict, calls: list) -> None:
    def handler(route):
        calls.append(json.loads(route.request.post_data))
        route.fulfill(json=payload)

    page.route(TEST_URL, handler)


def test_check_connection_sends_current_draft_and_shows_models(page: Page, r5_2_server: str) -> None:
    page = _open_provider_card(page, r5_2_server)
    calls: list = []
    _mock(
        page,
        {"ok": True, "status_code": 200, "latency_ms": 42, "error": None,
         "models": ["m-a", "m-b"], "reply_preview": None},
        calls,
    )
    card = page.locator("#providersList .provider-card").first
    card.locator(".provider-base-url-input").fill("https://draft.invalid/v2")
    card.locator(".provider-test-connection-button").click()
    result = card.locator(".provider-test-result")
    expect(result).to_contain_text("42")
    expect(result).to_contain_text("2")
    assert len(calls) == 1
    assert calls[0]["mode"] == "models" and calls[0]["provider"] == "primary"
    assert calls[0]["draft"]["baseUrl"] == "https://draft.invalid/v2"
    assert card.locator("datalist option").count() == 2


def test_chat_test_needs_model_and_confirmation(page: Page, r5_2_server: str) -> None:
    page = _open_provider_card(page, r5_2_server)
    calls: list = []
    _mock(
        page,
        {"ok": True, "status_code": 200, "latency_ms": 7, "error": None,
         "models": None, "reply_preview": "OK-reply"},
        calls,
    )
    card = page.locator("#providersList .provider-card").first
    chat = card.locator(".provider-test-chat-button")

    chat.click()  # без модели запрос не уходит и диалога нет
    expect(card.locator(".provider-test-result")).to_have_attribute("data-state", "fail")
    expect(page.locator("#providerTestConfirmOverlay")).to_be_hidden()
    assert calls == []

    card.locator(".provider-test-model-input").fill("chat")
    chat.click()
    expect(page.locator("#providerTestConfirmOverlay")).to_be_visible()
    page.locator("#providerTestConfirmOverlay [data-dialog-close]").click()
    expect(page.locator("#providerTestConfirmOverlay")).to_be_hidden()
    assert calls == []

    chat.click()
    page.locator("#providerTestConfirmButton").click()
    expect(card.locator(".provider-test-result")).to_contain_text("OK-reply")
    assert calls[0]["mode"] == "chat" and calls[0]["model"] == "chat"


def test_provider_error_is_shown_as_text(page: Page, r5_2_server: str) -> None:
    page = _open_provider_card(page, r5_2_server)
    _mock(
        page,
        {"ok": False, "status_code": 401, "latency_ms": 9, "error": "<b>bad key</b>",
         "models": None, "reply_preview": None},
        [],
    )
    card = page.locator("#providersList .provider-card").first
    card.locator(".provider-test-connection-button").click()
    result = card.locator(".provider-test-result")
    expect(result).to_have_attribute("data-state", "fail")
    expect(result).to_contain_text("<b>bad key</b>")
    expect(result.locator("b")).to_have_count(0)
