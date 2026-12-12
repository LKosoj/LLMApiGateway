"""Браузерные тесты песочницы: блок «кто ответил» и копирование curl/Python."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, expect

from tests.test_r5_2_ui_acceptance_browser import MASTER_KEY, _login, r5_2_server

__all__ = ["r5_2_server"]
pytestmark = pytest.mark.browser

REQUEST_ID = "req-route-123"
CLIPBOARD_STUB = """
window.__copied = [];
Object.defineProperty(navigator, 'clipboard', {
    configurable: true,
    value: {writeText: (text) => { window.__copied.push(text); return Promise.resolve(); }},
});
"""


def _sse() -> str:
    chunk = json.dumps({"choices": [{"delta": {"content": "hello"}}]})
    return f"data: {chunk}\n\ndata: [DONE]\n\n"


def _open_chat(page: Page, base_url: str, attempts_handler) -> list[dict]:
    _login(page.context, base_url, MASTER_KEY)
    page.add_init_script(CLIPBOARD_STUB)
    sent: list[dict] = []
    page.route(
        "**/v1/ui/playground/models",
        lambda route: route.fulfill(json={"chat": ["gw/chat"], "providers": []}),
    )

    def completion(route):
        sent.append(json.loads(route.request.post_data))
        route.fulfill(
            status=200,
            headers={"content-type": "text/event-stream", "X-Request-ID": REQUEST_ID},
            body=_sse(),
        )

    page.route("**/v1/chat/completions", completion)
    page.route(f"**/v1/api/requests/{REQUEST_ID}/attempts", attempts_handler)
    page.goto(f"{base_url}/v1/ui/playground")
    page.locator('[data-playground-section-tab="chat"]').click()
    expect(page.locator("#simpleChatForm")).to_be_visible()
    return sent


def _send(page: Page, text: str = "ping") -> None:
    page.locator("#simpleChatInput").fill(text)
    page.locator("#simpleChatForm .run-button").click()


def test_chat_shows_who_answered_and_attempt_count(page: Page, r5_2_server: str) -> None:
    attempts = {
        "request_id": REQUEST_ID,
        "attempts": [
            {"attempt_number": 1, "gateway_model": "gw/chat", "provider": "slowprov", "model": "m-slow",
             "success": False, "error_type": "timeout", "error_message": "t", "duration_ms": 900},
            {"attempt_number": 2, "gateway_model": "gw/chat", "provider": "goodprov", "model": "m-good",
             "success": True, "error_type": None, "error_message": None, "duration_ms": 300},
        ],
    }
    _open_chat(page, r5_2_server, lambda route: route.fulfill(json=attempts))
    _send(page)
    info = page.locator('[data-info-for="chat"]')
    expect(info).to_contain_text("goodprov / m-good")
    expect(info.locator(".route-count")).to_contain_text("2")
    expect(info.locator(".route-attempts li")).to_have_count(2)
    expect(info.locator(".route-attempts li").first).to_contain_text("timeout")


def test_missing_attempts_show_no_data_without_page_error(page: Page, r5_2_server: str) -> None:
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    _open_chat(page, r5_2_server, lambda route: route.fulfill(status=404, json={"detail": "none"}))
    _send(page)
    expect(page.locator('[data-info-for="chat"] [data-route-for="chat"]')).to_have_attribute("data-state", "empty")
    expect(page.locator("body")).to_contain_text("hello")
    assert errors == []


def test_copy_curl_and_python_use_placeholder_not_the_key(page: Page, r5_2_server: str) -> None:
    sent = _open_chat(page, r5_2_server, lambda route: route.fulfill(status=404, json={}))
    _send(page, "what's up")
    info = page.locator('[data-info-for="chat"]')
    info.locator('[data-copy-kind="curl"]').click()
    expect(info.locator(".playground-copy-notice")).not_to_be_empty()
    info.locator('[data-copy-kind="python"]').click()
    copied = page.evaluate("window.__copied")
    assert len(copied) == 2
    curl, python = copied
    assert "/v1/chat/completions" in curl and '"gw/chat"' in curl
    assert "$LLM_GATEWAY_API_KEY" in curl
    assert "what'\\''s up" in curl  # одинарная кавычка экранирована для shell
    assert "LLM_GATEWAY_API_KEY" in python and '"model": "gw/chat"' in python
    assert "requests.post(" in python
    for text in copied:
        assert MASTER_KEY not in text
    assert sent[0]["model"] == "gw/chat"
