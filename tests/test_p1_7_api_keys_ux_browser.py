"""Browser coverage for P1-7: explicit allowed-models UX, If-Match conflicts,
and the keys-table search/sort controls.

Three UX problems this closes:
  1. An empty ``allowed_models`` list used to implicitly mean "all configured
     models" - confusing and easy to misread as "no models allowed". The
     create/edit form now has an explicit "All configured models" /
     "Only selected models" radio toggle.
  2. ``PATCH`` used to apply unconditionally, so two tabs editing the same key
     could silently clobber each other. The client now sends the ``ETag``
     read on ``GET`` as ``If-Match``; a stale save renders a conflict alert
     inside the dialog instead of losing the draft.
  3. The keys table had no way to find or order rows once there were more
     than a handful of keys.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect

from tests.test_ui_regression import (
    provider_mock,
    server,
)
from tests.ui_server_helpers import create_authenticated_session


__all__ = ["provider_mock", "server"]
pytestmark = pytest.mark.browser


def _setup_session(page: Page, server: str) -> None:
    page.add_init_script(
        "if (localStorage.getItem('llmgateway:locale') === null) "
        "localStorage.setItem('llmgateway:locale', 'en');"
        "if (localStorage.getItem('llmgateway:theme') === null) "
        "localStorage.setItem('llmgateway:theme', 'light');"
    )
    session = create_authenticated_session(server, "test-key")
    page.context.add_cookies(
        [{"name": "llmgateway_session", "value": session, "url": server}]
    )


def test_create_with_all_models_mode_sends_null_allowed_models(
    page: Page, server: str
) -> None:
    captured: dict = {}

    def api_keys_route(route) -> None:
        request = route.request
        if request.method == "POST":
            body = request.post_data_json
            captured["post_body"] = body
            route.fulfill(
                status=201,
                json={
                    "id": 101,
                    "name": body["name"],
                    "api_key": "lgk_created_secret",
                    "budget_usd": body.get("budget_usd"),
                    "spent_usd": 0.0,
                    "budget_period": body.get("budget_period"),
                    "rpm": body.get("rpm"),
                    "tpm": body.get("tpm"),
                    "allowed_models": body.get("allowed_models") or [],
                    "disabled": False,
                    "metadata": body.get("metadata"),
                    "created_at": "2026-07-20T00:00:00Z",
                    "last_used_at": None,
                },
            )
            return
        route.fulfill(status=200, json={"keys": []})

    _setup_session(page, server)
    page.route(f"{server}/v1/admin/api-keys**", api_keys_route)
    page.route(
        f"{server}/v1/models",
        lambda route: route.fulfill(status=200, json={"data": []}),
    )
    page.goto(f"{server}/v1/ui/api-keys")
    expect(page.locator(".api-keys-empty")).to_be_visible()

    page.locator("#createKeyBtn").click()
    expect(page.locator("#keyModal")).to_be_visible()
    expect(page.locator("#allowedModelsModeAll")).to_be_checked()
    expect(page.locator("#allowedModelsList")).to_be_hidden()

    page.locator("#fieldName").fill("team-all")
    page.locator("#saveKeyBtn").click()

    expect(page.locator("#newKeyNotice")).to_be_visible()
    assert captured["post_body"]["allowed_models"] is None


def test_create_with_subset_mode_sends_selected_models(
    page: Page, server: str
) -> None:
    captured: dict = {}

    def api_keys_route(route) -> None:
        request = route.request
        if request.method == "POST":
            body = request.post_data_json
            captured["post_body"] = body
            route.fulfill(
                status=201,
                json={
                    "id": 102,
                    "name": body["name"],
                    "api_key": "lgk_created_secret",
                    "budget_usd": body.get("budget_usd"),
                    "spent_usd": 0.0,
                    "budget_period": body.get("budget_period"),
                    "rpm": body.get("rpm"),
                    "tpm": body.get("tpm"),
                    "allowed_models": body.get("allowed_models") or [],
                    "disabled": False,
                    "metadata": body.get("metadata"),
                    "created_at": "2026-07-20T00:00:00Z",
                    "last_used_at": None,
                },
            )
            return
        route.fulfill(status=200, json={"keys": []})

    _setup_session(page, server)
    page.route(f"{server}/v1/admin/api-keys**", api_keys_route)
    page.route(
        f"{server}/v1/models",
        lambda route: route.fulfill(
            status=200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]}
        ),
    )
    page.goto(f"{server}/v1/ui/api-keys")
    expect(page.locator(".api-keys-empty")).to_be_visible()

    page.locator("#createKeyBtn").click()
    expect(page.locator("#keyModal")).to_be_visible()
    page.locator("#allowedModelsModeSubset").check()
    expect(page.locator("#allowedModelsList")).to_be_visible()
    expect(page.locator("#allowedModelsList")).to_have_attribute(
        "data-model-catalog-state", "ready"
    )
    page.locator('#allowedModelsList input[value="model-a"]').check()

    page.locator("#fieldName").fill("team-subset")
    page.locator("#saveKeyBtn").click()

    expect(page.locator("#newKeyNotice")).to_be_visible()
    assert captured["post_body"]["allowed_models"] == ["model-a"]


def test_edit_conflict_shows_alert_and_preserves_draft(
    page: Page, server: str
) -> None:
    record = {
        "id": 7,
        "name": "team-conflict",
        "api_key": "lgk_conflict_secret",
        "budget_usd": None,
        "spent_usd": 0.0,
        "budget_period": "none",
        "rpm": None,
        "tpm": None,
        "allowed_models": [],
        "disabled": False,
        "metadata": None,
        "created_at": "2026-07-15T10:00:00Z",
        "last_used_at": None,
    }

    def api_keys_route(route) -> None:
        request = route.request
        if request.method == "PATCH":
            route.fulfill(
                status=412,
                json={
                    "detail": "API key was modified by another request; reload and retry",
                    "current": {**record, "budget_usd": 25, "api_key": "secret-must-not-leak"},
                    "error": {
                        "message": "API key was modified by another request; reload and retry",
                        "type": "invalid_request_error",
                        "code": "api_key_conflict",
                    },
                },
            )
            return
        if request.url.rstrip("/").endswith("/v1/admin/api-keys"):
            route.fulfill(status=200, json={"keys": [record]})
            return
        # GET single record (revealFullApiKey), carries the ETag used as
        # If-Match on save.
        route.fulfill(status=200, json=record, headers={"ETag": '"etag-1"'})

    _setup_session(page, server)
    page.route(f"{server}/v1/admin/api-keys**", api_keys_route)
    page.route(
        f"{server}/v1/models",
        lambda route: route.fulfill(status=200, json={"data": []}),
    )
    page.goto(f"{server}/v1/ui/api-keys")
    expect(page.locator('tr[data-key-id="7"]')).to_be_visible()

    page.locator('button[data-action="edit"]').click()
    expect(page.locator("#keyModal")).to_be_visible()
    # Wait for revealFullApiKey() to resolve so currentRecordEtag is captured
    # before the save below evaluates the If-Match precondition.
    expect(page.locator("#newKeyValue")).to_have_text("lgk_conflict_secret")

    page.locator("#fieldName").fill("team-conflict-renamed")
    page.locator("#saveKeyBtn").click()

    expect(page.locator("#modalError")).to_contain_text(
        "This API key was changed elsewhere while you were editing it."
    )
    expect(page.locator("#modalError")).to_have_attribute("role", "alert")
    expect(page.locator("#modalErrorDetail")).to_contain_text("team-conflict-renamed")
    expect(page.locator("#modalErrorDetail")).to_contain_text("budget_usd: null → 25")
    expect(page.locator("#modalErrorDetail")).not_to_contain_text("secret-must-not-leak")
    # The draft must survive: the dialog stays open with the typed value.
    expect(page.locator("#keyModal")).to_be_visible()
    expect(page.locator("#fieldName")).to_have_value("team-conflict-renamed")
    # Page-level message area sits behind the inert background while the
    # modal is open, so it must stay untouched.
    expect(page.locator("#messageArea")).to_have_text("")


def test_search_and_sort_the_keys_table(page: Page, server: str) -> None:
    def _record(key_id: int, name: str, created_at: str, last_used_at: str) -> dict:
        return {
            "id": key_id,
            "name": name,
            "api_key": f"lgk_{key_id}",
            "budget_usd": None,
            "spent_usd": 0.0,
            "budget_period": "none",
            "rpm": None,
            "tpm": None,
            "allowed_models": [],
            "disabled": False,
            "metadata": None,
            "created_at": created_at,
            "last_used_at": last_used_at,
        }

    records = [
        _record(1, "Zebra", "2026-07-01T00:00:00Z", "2026-07-10T00:00:00Z"),
        _record(2, "Alpha", "2026-07-05T00:00:00Z", "2026-07-01T00:00:00Z"),
        _record(3, "Middle", "2026-07-03T00:00:00Z", "2026-07-15T00:00:00Z"),
    ]

    _setup_session(page, server)
    page.route(
        f"{server}/v1/admin/api-keys**",
        lambda route: route.fulfill(status=200, json={"keys": records}),
    )
    page.route(
        f"{server}/v1/models",
        lambda route: route.fulfill(status=200, json={"data": []}),
    )
    page.goto(f"{server}/v1/ui/api-keys")
    expect(page.locator("tr[data-key-id]")).to_have_count(3)

    def row_order() -> list[str]:
        return page.locator("tr[data-key-id]").evaluate_all(
            "els => els.map(el => el.dataset.keyId)"
        )

    # Default sort: name ascending.
    expect(page.locator("#sortByName")).to_have_attribute("data-sort-direction", "asc")
    assert row_order() == ["2", "3", "1"]

    page.locator("#keysSearchInput").fill("mid")
    expect(page.locator("tr[data-key-id]")).to_have_count(1)
    assert row_order() == ["3"]

    page.locator("#keysSearchInput").fill("")
    expect(page.locator("tr[data-key-id]")).to_have_count(3)

    page.locator("#sortByCreated").click()
    expect(page.locator("#sortByCreated")).to_have_attribute("data-sort-direction", "asc")
    assert row_order() == ["1", "3", "2"]

    page.locator("#sortByCreated").click()
    expect(page.locator("#sortByCreated")).to_have_attribute("data-sort-direction", "desc")
    assert row_order() == ["2", "3", "1"]

    page.locator("#sortByLastUsed").click()
    expect(page.locator("#sortByLastUsed")).to_have_attribute("data-sort-direction", "asc")
    assert row_order() == ["2", "1", "3"]


def test_create_saves_etag_for_immediate_subsequent_patch(
    page: Page, server: str
) -> None:
    captured: dict = {}

    def api_keys_route(route) -> None:
        request = route.request
        if request.method == "POST":
            body = request.post_data_json
            route.fulfill(
                status=201,
                headers={"ETag": '"etag-after-post"'},
                json={
                    "id": 105,
                    "name": body["name"],
                    "api_key": "lgk_post_secret",
                    "budget_usd": body.get("budget_usd"),
                    "spent_usd": 0.0,
                    "budget_period": body.get("budget_period"),
                    "rpm": body.get("rpm"),
                    "tpm": body.get("tpm"),
                    "allowed_models": body.get("allowed_models") or [],
                    "disabled": False,
                    "metadata": body.get("metadata"),
                    "created_at": "2026-07-20T00:00:00Z",
                    "last_used_at": None,
                },
            )
            return
        if request.method == "PATCH":
            captured["if_match"] = request.headers.get("if-match")
            body = request.post_data_json
            captured["patch_body"] = body
            route.fulfill(
                status=200,
                headers={"ETag": '"etag-after-patch"'},
                json={
                    "id": 105,
                    "name": body["name"],
                    "api_key": "lgk_post_secret",
                    "budget_usd": body.get("budget_usd"),
                    "spent_usd": 0.0,
                    "budget_period": body.get("budget_period"),
                    "rpm": body.get("rpm"),
                    "tpm": body.get("tpm"),
                    "allowed_models": body.get("allowed_models") or [],
                    "disabled": body.get("disabled", False),
                    "metadata": body.get("metadata"),
                    "created_at": "2026-07-20T00:00:00Z",
                    "last_used_at": None,
                },
            )
            return
        route.fulfill(status=200, json={"keys": []})

    _setup_session(page, server)
    page.route(f"{server}/v1/admin/api-keys**", api_keys_route)
    page.route(
        f"{server}/v1/models",
        lambda route: route.fulfill(status=200, json={"data": []}),
    )
    page.goto(f"{server}/v1/ui/api-keys")
    expect(page.locator(".api-keys-empty")).to_be_visible()

    page.locator("#createKeyBtn").click()
    expect(page.locator("#keyModal")).to_be_visible()
    page.locator("#fieldName").fill("team-fresh")
    page.locator("#saveKeyBtn").click()

    expect(page.locator("#newKeyNotice")).to_be_visible()
    expect(page.locator("#newKeyValue")).to_have_text("lgk_post_secret")

    # Immediately edit the newly created key in the same open modal without
    # closing/reopening: PATCH must reuse the ETag returned by POST.
    page.locator("#fieldName").fill("team-fresh-updated")
    page.locator("#saveKeyBtn").click()

    expect(page.locator("#keyModal")).to_be_hidden()
    assert captured["if_match"] == '"etag-after-post"'
    assert captured["patch_body"]["name"] == "team-fresh-updated"


def test_edit_uses_fresh_record_and_sends_only_changes(page: Page, server: str) -> None:
    record = {
        "id": 9, "name": "fresh", "api_key": "secret", "budget_usd": 10,
        "budget_period": "monthly", "rpm": 12, "tpm": 34,
        "allowed_models": ["model-a"], "disabled": False, "metadata": None,
    }
    captured = {}

    def route_handler(route) -> None:
        request = route.request
        if request.method == "PATCH":
            captured["body"] = request.post_data_json
            captured["etag"] = request.headers.get("if-match")
            route.fulfill(status=200, json={**record, **captured["body"]})
        elif request.url.endswith("/9"):
            route.fulfill(status=200, json=record, headers={"ETag": '"fresh"'})
        else:
            route.fulfill(status=200, json={"keys": [{**record, "name": "stale"}]})

    _setup_session(page, server)
    page.route(f"{server}/v1/admin/api-keys**", route_handler)
    page.route(f"{server}/v1/models", lambda route: route.fulfill(status=200, json={"data": []}))
    page.goto(f"{server}/v1/ui/api-keys")
    page.locator('button[data-action="edit"]').click()
    expect(page.locator("#fieldName")).to_have_value("fresh")
    expect(page.locator("#modalTitle")).to_contain_text("fresh")
    page.locator("#fieldName").fill("renamed")
    page.locator("#allowedModelsModeAll").check()
    page.locator("#saveKeyBtn").click()
    expect(page.locator("#keyModal")).to_be_hidden()
    assert captured == {"body": {"name": "renamed", "allowed_models": []}, "etag": '"fresh"'}


def test_edit_loading_blocks_input_and_create_recovers(page: Page, server: str) -> None:
    record = {"id": 12, "name": "fresh", "api_key": "secret", "budget_usd": None,
              "budget_period": "none", "rpm": None, "tpm": None,
              "allowed_models": [], "disabled": False, "metadata": None}
    _setup_session(page, server)
    page.add_init_script("""(() => {
        const original = window.fetch;
        window.fetch = (...args) => String(args[0]).endsWith('/v1/admin/api-keys/12')
            ? new Promise(resolve => { window.releaseKey = () => resolve(new Response(
                JSON.stringify({id: 12, name: 'fresh', api_key: 'secret', budget_usd: null,
                budget_period: 'none', rpm: null, tpm: null, allowed_models: [], disabled: false, metadata: null}),
                {status: 200, headers: {'Content-Type': 'application/json', 'ETag': '"fresh"'}})); })
            : original(...args);
    })()""")
    page.route(f"{server}/v1/admin/api-keys**", lambda route: route.fulfill(json={"keys": [record]}))
    page.route(f"{server}/v1/models", lambda route: route.fulfill(json={"data": []}))
    page.goto(f"{server}/v1/ui/api-keys")
    page.locator('button[data-action="edit"]').click()
    expect(page.locator('#fieldName')).to_be_disabled()
    expect(page.locator('#saveKeyBtn')).to_be_disabled()
    page.evaluate('window.releaseKey()')
    expect(page.locator('#fieldName')).to_have_value('fresh')
    expect(page.locator('#fieldName')).to_be_enabled()
    page.locator('#cancelKeyBtn').click()
    page.locator('#createKeyBtn').click()
    expect(page.locator('#fieldName')).to_be_enabled()
    expect(page.locator('#saveKeyBtn')).to_be_enabled()


def test_two_tabs_report_conflict_and_keep_both_changes(page: Page, server: str) -> None:
    record = {"id": 13, "name": "original", "api_key": "secret", "budget_usd": 10,
              "budget_period": "none", "rpm": None, "tpm": None,
              "allowed_models": [], "disabled": False, "metadata": None}
    version = ['"v1"']

    def handle(route):
        request = route.request
        if request.method == 'PATCH':
            if request.headers.get('if-match') != version[0]:
                route.fulfill(status=412, json={"current": record})
            else:
                record.update(request.post_data_json)
                version[0] = '"v2"'
                route.fulfill(json=record, headers={'ETag': version[0]})
        elif request.url.endswith('/13'):
            route.fulfill(json=record, headers={'ETag': version[0]})
        else:
            route.fulfill(json={"keys": [record]})

    _setup_session(page, server)
    page.context.route(f'{server}/v1/admin/api-keys**', handle)
    page.context.route(f'{server}/v1/models', lambda route: route.fulfill(json={"data": []}))
    other = page.context.new_page()
    for tab in (page, other):
        tab.goto(f'{server}/v1/ui/api-keys')
        tab.locator('button[data-action="edit"]').click()
        expect(tab.locator('#fieldName')).to_have_value('original')
    page.locator('#fieldBudget').fill('20')
    page.locator('#saveKeyBtn').click()
    expect(page.locator('#keyModal')).to_be_hidden()
    other.locator('#fieldName').fill('draft')
    other.locator('#saveKeyBtn').click()
    expect(other.locator('#modalErrorDetail')).to_contain_text('draft')
    expect(other.locator('#modalErrorDetail')).to_contain_text('budget_usd: 10 → 20')
    expect(other.locator('#fieldName')).to_have_value('draft')
    other.close()


def test_invalid_number_cannot_clear_budget_and_zero_and_empty_are_preserved(page: Page, server: str) -> None:
    record = {"id": 9, "name": "fresh", "api_key": "secret", "budget_usd": 10,
              "budget_period": "none", "rpm": 12, "tpm": 34,
              "allowed_models": [], "disabled": False, "metadata": None}
    patches = []

    def route_handler(route) -> None:
        if route.request.method == "PATCH":
            patches.append(route.request.post_data_json)
            route.fulfill(json={**record, **patches[-1]})
        elif route.request.url.endswith("/9"):
            route.fulfill(json=record, headers={"ETag": '"fresh"'})
        else:
            route.fulfill(json={"keys": [record]})

    _setup_session(page, server)
    page.route(f"{server}/v1/admin/api-keys**", route_handler)
    page.route(f"{server}/v1/models", lambda route: route.fulfill(json={"data": []}))
    page.goto(f"{server}/v1/ui/api-keys")
    page.locator('button[data-action="edit"]').click()
    expect(page.locator("#fieldBudget")).to_have_value("10")
    for field in ("Budget", "Rpm", "Tpm"):
        inp = page.locator(f"#field{field}")
        inp.fill("")
        inp.press_sequentially("1e")
        page.locator("#saveKeyBtn").click()
        expect(page.locator(f"#field{field}Error")).to_be_visible()
        assert "()" not in page.locator(f"#field{field}Error").inner_text()
        assert not patches
        inp.fill("-1")
        page.locator("#saveKeyBtn").click()
        expect(page.locator(f"#field{field}Error")).to_be_visible()
        assert "()" not in page.locator(f"#field{field}Error").inner_text()
        assert not patches
        inp.fill("0")
    page.locator("#saveKeyBtn").click()
    expect(page.locator("#keyModal")).to_be_hidden()
    assert patches[-1] == {"budget_usd": 0, "rpm": 0, "tpm": 0}
    page.locator('button[data-action="edit"]').click()
    expect(page.locator("#fieldBudget")).to_have_value("10")
    for field in ("Budget", "Rpm", "Tpm"):
        page.locator(f"#field{field}").fill("")
    page.locator("#saveKeyBtn").click()
    expect(page.locator("#keyModal")).to_be_hidden()
    assert patches[-1] == {"budget_usd": None, "rpm": None, "tpm": None}


@pytest.mark.parametrize("locale", ["en", "ru"])
def test_mobile_key_cards_keep_data_and_actions(page: Page, server: str, locale: str) -> None:
    _setup_session(page, server)
    page.add_init_script(f"localStorage.setItem('llmgateway:locale', '{locale}');")
    record = {"id": 9, "name": "long" * 100, "api_key": "secret-long-value", "budget_usd": 10,
              "spent_usd": 2, "budget_period": "monthly", "rpm": 12, "tpm": 34,
              "allowed_models": ["model-" * 80], "disabled": False, "metadata": None}
    page.route(f"{server}/v1/admin/api-keys**", lambda route: route.fulfill(json={"keys": [record]}))
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{server}/v1/ui/api-keys")
    row = page.locator('tr[data-key-id="9"]')
    expect(row.locator('button[data-action="edit"]')).to_be_visible()
    expect(row.locator('button[data-action="delete"]')).to_be_visible()
    assert row.locator("td").count() == 9
    assert row.locator("td").nth(6).inner_text() == record["allowed_models"][0]
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert row.locator("td").nth(0).evaluate("el => el.scrollWidth <= el.clientWidth")
    assert row.locator("td").nth(6).evaluate("el => el.scrollWidth <= el.clientWidth")
    assert row.locator("td").nth(6).get_attribute("data-label") == ("Allowed Models" if locale == "en" else "Разрешённые модели")
    page.set_viewport_size({"width": 1280, "height": 844})
    assert page.locator(".keys-table").evaluate("el => getComputedStyle(el).display") == "table"


def test_create_finishes_after_modal_reopened(page: Page, server: str) -> None:
    created = {'done': False}

    def api_keys_route(route) -> None:
        if route.request.method == 'POST':
            created['done'] = True
            route.fulfill(status=201, json={'id': 101, 'name': 'first', 'api_key': 'secret'})
        else:
            keys = [{'id': 101, 'name': 'first', 'api_key': 'secret', 'disabled': False,
                     'spent_usd': 0, 'budget_usd': None, 'rpm': None, 'tpm': None,
                     'created_at': None, 'last_used_at': None}] if created['done'] else []
            route.fulfill(status=200, json={'keys': keys})

    _setup_session(page, server)
    page.route(f'{server}/v1/admin/api-keys**', api_keys_route)
    page.route(f'{server}/v1/models', lambda route: route.fulfill(status=200, json={'data': []}))
    page.goto(f'{server}/v1/ui/api-keys')
    page.evaluate('''() => {
        const original = window.fetch;
        window.fetch = async (...args) => {
            const response = await original(...args);
            if (args[1]?.method === 'POST' && String(args[0]).includes('/api-keys')) {
                await new Promise(resolve => { window.releaseCreate = resolve; });
            }
            return response;
        };
    }''')
    page.locator('#createKeyBtn').click()
    page.locator('#fieldName').fill('first')
    page.locator('#saveKeyBtn').click()
    expect(page.locator('#saveKeyBtn')).to_be_disabled()
    expect(page.locator('#fieldName')).to_be_disabled()
    expect(page.locator('#fieldBudgetPeriod')).to_be_disabled()
    page.locator('#keyModal').press('Escape')
    page.locator('#createKeyBtn').click()
    expect(page.locator('#fieldName')).to_be_enabled()
    page.locator('#fieldName').fill('second')
    page.evaluate('window.releaseCreate()')
    expect(page.locator('#fieldName')).to_have_value('second')
    expect(page.locator('tr[data-key-id="101"]')).to_be_visible()


def test_edit_finishes_after_modal_reopened(page: Page, server: str) -> None:
    record = {"id": 13, "name": "original", "api_key": "secret", "budget_usd": None,
              "budget_period": "none", "rpm": None, "tpm": None,
              "allowed_models": [], "disabled": False, "metadata": None}

    def handle(route):
        if route.request.method == 'PATCH':
            record.update(route.request.post_data_json)
            route.fulfill(json=record, headers={'ETag': '"v2"'})
        elif route.request.url.endswith('/13'):
            route.fulfill(json=record, headers={'ETag': '"v1"'})
        else:
            route.fulfill(json={"keys": [record]})

    _setup_session(page, server)
    page.route(f'{server}/v1/admin/api-keys**', handle)
    page.route(f'{server}/v1/models', lambda route: route.fulfill(json={"data": []}))
    page.goto(f'{server}/v1/ui/api-keys')
    page.evaluate('''() => {
        const original = window.fetch;
        window.fetch = async (...args) => {
            const response = await original(...args);
            if (args[1]?.method === 'PATCH') await new Promise(resolve => { window.releasePatch = resolve; });
            return response;
        };
    }''')
    page.locator('button[data-action="edit"]').click()
    expect(page.locator('#fieldName')).to_have_value('original')
    page.locator('#fieldName').fill('updated')
    page.locator('#saveKeyBtn').click()
    expect(page.locator('#saveKeyBtn')).to_be_disabled()
    page.locator('#keyModal').press('Escape')
    page.locator('#createKeyBtn').click()
    page.locator('#fieldName').fill('draft')
    page.wait_for_function('typeof window.releasePatch === "function"')
    page.evaluate('window.releasePatch()')
    expect(page.locator('tr[data-key-id="13"]')).to_contain_text('updated')
    expect(page.locator('#fieldName')).to_have_value('draft')


def test_failed_edit_after_modal_reopened_keeps_new_draft(page: Page, server: str) -> None:
    record = {"id": 13, "name": "original", "api_key": "secret", "budget_usd": None,
              "budget_period": "none", "rpm": None, "tpm": None,
              "allowed_models": [], "disabled": False, "metadata": None}

    def handle(route):
        if route.request.method == 'PATCH':
            route.fulfill(status=500, json={"detail": "failed"})
        elif route.request.url.endswith('/13'):
            route.fulfill(json=record, headers={'ETag': '"v1"'})
        else:
            route.fulfill(json={"keys": [record]})

    _setup_session(page, server)
    page.route(f'{server}/v1/admin/api-keys**', handle)
    page.route(f'{server}/v1/models', lambda route: route.fulfill(json={"data": []}))
    page.goto(f'{server}/v1/ui/api-keys')
    page.evaluate('''() => {
        const original = window.fetch;
        window.fetch = async (...args) => {
            const response = await original(...args);
            if (args[1]?.method === 'PATCH') await new Promise(resolve => { window.releasePatch = resolve; });
            return response;
        };
    }''')
    page.locator('button[data-action="edit"]').click()
    expect(page.locator('#fieldName')).to_have_value('original')
    page.locator('#fieldName').fill('failed')
    page.locator('#saveKeyBtn').click()
    expect(page.locator('#saveKeyBtn')).to_be_disabled()
    page.locator('#keyModal').press('Escape')
    page.locator('#createKeyBtn').click()
    page.locator('#fieldName').fill('draft')
    page.wait_for_function('typeof window.releasePatch === "function"')
    page.evaluate('window.releasePatch()')
    expect(page.locator('#fieldName')).to_have_value('draft')
    expect(page.locator('tr[data-key-id="13"]')).to_contain_text('original')
    expect(page.locator('#modalErrorDetail')).not_to_be_visible()


def test_save_error_restores_fields_without_enabling_previously_disabled_input(page: Page, server: str) -> None:
    _setup_session(page, server)
    page.route(f'{server}/v1/admin/api-keys**', lambda route: route.fulfill(
        status=500 if route.request.method == 'POST' else 200,
        json={'detail': 'failed'} if route.request.method == 'POST' else {'keys': []},
    ))
    page.route(f'{server}/v1/models', lambda route: route.fulfill(json={'data': []}))
    page.goto(f'{server}/v1/ui/api-keys')
    page.locator('#createKeyBtn').click()
    page.locator('#fieldName').fill('draft')
    page.locator('#fieldBudget').evaluate('(el) => { el.disabled = true; }')
    page.locator('#saveKeyBtn').click()
    expect(page.locator('#modalError')).to_be_visible()
    expect(page.locator('#fieldName')).to_be_enabled()
    expect(page.locator('#fieldBudget')).to_be_disabled()


def test_mobile_sort_select_stays_in_sync_with_buttons(page: Page, server: str) -> None:
    _setup_session(page, server)
    page.route(f'{server}/v1/admin/api-keys**', lambda route: route.fulfill(json={'keys': []}))
    page.goto(f'{server}/v1/ui/api-keys')
    page.locator('#sortByCreated').click()
    page.set_viewport_size({'width': 360, 'height': 800})
    expect(page.locator('#sortByCreated')).to_be_hidden()
    expect(page.locator('#keysSortSelect')).to_have_value('created:asc')
    page.locator('#keysSortSelect').select_option('lastUsed:desc')
    page.set_viewport_size({'width': 1280, 'height': 800})
    expect(page.locator('#sortByLastUsed')).to_have_attribute('data-sort-direction', 'desc')
