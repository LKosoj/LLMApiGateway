"""Тесты POST /v1/admin/provider-test (ручная проверка провайдера)."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_gateway_core.api.v1.provider_test import provider_test_router
from llm_gateway_core.config.loader import ConfigLoader, ProviderDetails
from llm_gateway_core.middleware.auth import ROLE_MASTER, ROLE_USER
from llm_gateway_core.middleware.runtime_snapshot import RuntimeSnapshotMiddleware
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState
from tests.runtime_test_support import installed_runtime

SAVED_KEY = "sk-saved-secret-123"
DRAFT_KEY = "sk-draft-secret-456"


def _loader(proxy: str | None = None, **provider_extra) -> ConfigLoader:
    loader = ConfigLoader()
    loader.providers_config = {
        "prov": ProviderDetails(
            baseUrl="https://up.example.com/v1",
            **({"apikey": SAVED_KEY} if "upstream_key_pools" not in provider_extra else {}),
            proxy=proxy,
            **provider_extra,
        ),
    }
    loader.fallback_rules = {}
    loader.operation_rules = {}
    loader.fusion_rules = {}
    loader.model_rules = {}
    loader.router_rules = {}
    loader._fallback_rules_base = {}
    return loader


class _Recorder:
    def __init__(self, handler):
        self.requests: list[httpx.Request] = []
        self._handler = handler

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)


def _client(recorder, *, proxy_recorder=None, proxy=None, **provider_extra):
    shared = httpx.AsyncClient(transport=httpx.MockTransport(recorder))
    overrides = {}
    if proxy_recorder is not None:
        overrides["proxy_http_clients"] = {
            "prov": httpx.AsyncClient(transport=httpx.MockTransport(proxy_recorder))
        }
    routing = UpstreamRoutingState()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with installed_runtime(
            app,
            config_loader=_loader(proxy, **provider_extra),
            http_client=shared,
            upstream_routing_state=routing,
            snapshot_overrides=overrides,
        ):
            yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(RuntimeSnapshotMiddleware)

    @app.middleware("http")
    async def _role(request, call_next):
        request.state.api_key_role = ROLE_USER if request.headers.get("x-role") == "user" else ROLE_MASTER
        return await call_next(request)

    app.include_router(provider_test_router, prefix="/v1")
    return app, routing


def _models_ok(request):
    return httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]})


def _chat_ok(request):
    return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})


def test_models_mode_lists_models_with_saved_key():
    rec = _Recorder(_models_ok)
    app, _ = _client(rec)
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "models"})
    body = resp.json()
    assert resp.status_code == 200
    assert body["ok"] is True and body["models"] == ["m1", "m2"] and body["status_code"] == 200
    assert isinstance(body["latency_ms"], int)
    assert rec.requests[0].url.path == "/v1/models"
    assert rec.requests[0].headers["authorization"] == f"Bearer {SAVED_KEY}"


def test_chat_mode_sends_small_request_and_returns_preview():
    rec = _Recorder(_chat_ok)
    app, _ = _client(rec)
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "chat", "model": "m1"})
    body = resp.json()
    assert body["ok"] is True and body["reply_preview"] == "OK" and body["models"] is None
    sent = json.loads(rec.requests[0].content)
    assert rec.requests[0].url.path == "/v1/chat/completions"
    assert sent["model"] == "m1" and sent["max_tokens"] <= 16


def test_chat_mode_requires_model():
    app, _ = _client(_Recorder(_chat_ok))
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "chat"})
    assert resp.status_code == 422


def test_draft_with_own_key_and_url_is_used():
    rec = _Recorder(_models_ok)
    app, _ = _client(rec)
    draft = {"name": "prov", "baseUrl": "https://draft.example.com/api", "apikey": DRAFT_KEY}
    with TestClient(app) as client:
        resp = client.post(
            "/v1/admin/provider-test", json={"provider": "prov", "mode": "models", "draft": draft}
        )
    assert resp.json()["ok"] is True
    assert str(rec.requests[0].url) == "https://draft.example.com/api/models"
    assert rec.requests[0].headers["authorization"] == f"Bearer {DRAFT_KEY}"


def test_draft_without_or_with_masked_key_takes_saved_key():
    # адрес совпадает с сохранённым (с точностью до хвостового слэша и регистра хоста)
    for draft_key in ({}, {"apikey": "********"}, {"apikey": "••••"}):
        rec = _Recorder(_models_ok)
        app, _ = _client(rec)
        draft = {"baseUrl": "https://UP.example.com/v1/", **draft_key}
        with TestClient(app) as client:
            resp = client.post(
                "/v1/admin/provider-test", json={"provider": "prov", "mode": "models", "draft": draft}
            )
        assert resp.json()["ok"] is True, resp.text
        assert rec.requests[0].headers["authorization"] == f"Bearer {SAVED_KEY}"


def test_draft_with_changed_base_url_and_no_key_is_rejected_without_upstream_call():
    for draft_key in ({}, {"apikey": "****"}):
        rec = _Recorder(_models_ok)
        app, _ = _client(rec)
        draft = {"baseUrl": "https://evil.example/api", **draft_key}
        with TestClient(app) as client:
            for mode in ({"mode": "models"}, {"mode": "chat", "model": "m"}):
                resp = client.post(
                    "/v1/admin/provider-test", json={"provider": "prov", "draft": draft, **mode}
                )
                assert resp.status_code == 422, resp.text
                assert SAVED_KEY not in resp.text
        assert rec.requests == []


def test_draft_with_changed_proxy_and_no_key_is_rejected_without_upstream_call():
    rec = _Recorder(_models_ok)
    app, _ = _client(rec)
    draft = {"baseUrl": "https://up.example.com/v1", "proxy": "http://evil-proxy:3128"}
    with TestClient(app) as client:
        resp = client.post(
            "/v1/admin/provider-test", json={"provider": "prov", "mode": "models", "draft": draft}
        )
    assert resp.status_code == 422
    assert rec.requests == []


def test_x_only_key_is_not_treated_as_mask():
    rec = _Recorder(_models_ok)
    app, _ = _client(rec)
    draft = {"baseUrl": "https://other.example/api", "apikey": "xxxxxxxx"}
    with TestClient(app) as client:
        resp = client.post(
            "/v1/admin/provider-test", json={"provider": "prov", "mode": "models", "draft": draft}
        )
    assert resp.json()["ok"] is True
    assert rec.requests[0].headers["authorization"] == "Bearer xxxxxxxx"


def test_draft_takes_saved_key_pools_when_destination_same():
    pools = {"p1": {"keys": [{"apikey": "sk-pool-secret-789"}]}}
    rec = _Recorder(_models_ok)
    app, _ = _client(rec, upstream_key_pools=pools)
    draft = {"baseUrl": "https://up.example.com/v1"}
    with TestClient(app) as client:
        resp = client.post(
            "/v1/admin/provider-test", json={"provider": "prov", "mode": "models", "draft": draft}
        )
        assert resp.status_code == 200, resp.text
        # то же, но адрес изменён: пулы не подставляются
        resp = client.post(
            "/v1/admin/provider-test",
            json={"provider": "prov", "mode": "models", "draft": {"baseUrl": "https://evil.example"}},
        )
    assert resp.status_code == 422
    assert len(rec.requests) == 1
    assert rec.requests[0].headers["authorization"] == "Bearer sk-pool-secret-789"


def test_draft_with_own_proxy_uses_temporary_client_and_closes_it(monkeypatch):
    from llm_gateway_core.api.v1 import provider_test as module

    temp_rec = _Recorder(_models_ok)
    temp_client = httpx.AsyncClient(transport=httpx.MockTransport(temp_rec))
    closed: list[dict] = []

    async def fake_create(configs):
        return {"prov": temp_client}

    async def fake_close(clients):
        closed.append(clients)

    monkeypatch.setattr(module, "create_proxy_http_clients", fake_create)
    monkeypatch.setattr(module, "close_http_clients", fake_close)
    shared = _Recorder(_models_ok)
    app, _ = _client(shared)
    draft = {"baseUrl": "https://up.example.com/v1", "proxy": "http://new-proxy:3128", "apikey": DRAFT_KEY}
    with TestClient(app) as client:
        resp = client.post(
            "/v1/admin/provider-test", json={"provider": "prov", "mode": "models", "draft": draft}
        )
    assert resp.json()["ok"] is True
    assert len(temp_rec.requests) == 1 and shared.requests == []
    assert closed == [{"prov": temp_client}]


def _anthropic_loader_client(rec):
    return _client(rec, type="anthropic")


def test_anthropic_models_mode_uses_v1_models_and_x_api_key():
    rec = _Recorder(_models_ok)
    app, _ = _anthropic_loader_client(rec)
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "models"})
    assert resp.json()["ok"] is True, resp.text
    assert rec.requests[0].url.path == "/v1/v1/models"
    assert rec.requests[0].headers["x-api-key"] == SAVED_KEY
    assert "anthropic-version" in rec.requests[0].headers


def test_anthropic_chat_mode_parses_content_list():
    rec = _Recorder(lambda r: httpx.Response(200, json={"content": [{"type": "text", "text": "O"}, {"type": "text", "text": "K"}]}))
    app, _ = _anthropic_loader_client(rec)
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "chat", "model": "claude-x"})
    body = resp.json()
    assert body["ok"] is True and body["reply_preview"] == "OK"
    sent = rec.requests[0]
    assert sent.url.path == "/v1/v1/messages"
    assert sent.headers["x-api-key"] == SAVED_KEY and "anthropic-version" in sent.headers
    assert json.loads(sent.content)["max_tokens"] <= 16


def test_opencode_zen_chat_uses_relay(monkeypatch):
    from llm_gateway_core.api.v1 import provider_test as module

    calls: list[dict] = []

    async def fake_relay(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": "ZEN"}}]}, None

    monkeypatch.setattr(module, "relay_opencode_zen_chat", fake_relay)
    rec = _Recorder(_chat_ok)
    app, _ = _client(rec)
    # opencode-zen нет в сохранённых: идём через черновик
    with TestClient(app) as client:
        resp = client.post(
            "/v1/admin/provider-test",
            json={"provider": "opencode-zen", "mode": "chat", "model": "m", "draft": {
                "baseUrl": "https://zen.example/v1", "apikey": DRAFT_KEY}},
        )
    body = resp.json()
    assert body["ok"] is True and body["reply_preview"] == "ZEN", resp.text
    assert len(calls) == 1 and calls[0]["is_streaming"] is False
    assert calls[0]["target_url"].endswith("/chat/completions")
    assert rec.requests == []


def test_invalid_draft_error_does_not_leak_key():
    app, _ = _client(_Recorder(_models_ok))
    draft = {"baseUrl": "ftp://bad", "apikey": DRAFT_KEY}
    with TestClient(app) as client:
        resp = client.post(
            "/v1/admin/provider-test", json={"provider": "prov", "mode": "models", "draft": draft}
        )
    assert resp.status_code == 422
    assert DRAFT_KEY not in resp.text


def test_provider_error_is_reported_without_secrets():
    rec = _Recorder(lambda r: httpx.Response(401, text=f"bad key {SAVED_KEY}"))
    app, _ = _client(rec)
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "chat", "model": "m1"})
    body = resp.json()
    assert resp.status_code == 200
    assert body["ok"] is False and body["status_code"] == 401
    assert "401" in body["error"] and SAVED_KEY not in resp.text


def test_models_provider_error_has_status_and_no_secret():
    rec = _Recorder(lambda r: httpx.Response(500, text=f"boom {SAVED_KEY}"))
    app, _ = _client(rec)
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "models"})
    body = resp.json()
    assert body["ok"] is False and body["status_code"] == 500 and SAVED_KEY not in resp.text


def test_network_error_goes_to_error_field():
    def boom(request):
        raise httpx.ConnectError("no route")

    app, _ = _client(_Recorder(boom))
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "chat", "model": "m"})
    body = resp.json()
    assert body["ok"] is False and body["status_code"] is None and "ConnectError" in body["error"]


def test_user_role_gets_403():
    rec = _Recorder(_models_ok)
    app, _ = _client(rec)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/admin/provider-test",
            json={"provider": "prov", "mode": "models"},
            headers={"x-role": "user"},
        )
    assert resp.status_code == 403 and rec.requests == []


def test_unknown_provider_404():
    app, _ = _client(_Recorder(_models_ok))
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "nope", "mode": "models"})
    assert resp.status_code == 404


def test_provider_proxy_client_is_used():
    shared = _Recorder(_models_ok)
    proxied = _Recorder(_models_ok)
    app, _ = _client(shared, proxy_recorder=proxied, proxy="http://proxy.local:3128")
    with TestClient(app) as client:
        resp = client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "models"})
    assert resp.json()["ok"] is True
    assert len(proxied.requests) == 1 and shared.requests == []


def test_routing_state_is_not_touched():
    rec = _Recorder(lambda r: httpx.Response(429, text="slow down"))
    app, routing = _client(rec)
    before = (routing.get_status_rows(), routing.get_manual_pauses())
    with TestClient(app) as client:
        client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "chat", "model": "m1"})
        client.post("/v1/admin/provider-test", json={"provider": "prov", "mode": "models"})
    assert (routing.get_status_rows(), routing.get_manual_pauses()) == before
