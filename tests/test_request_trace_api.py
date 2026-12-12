"""Попытки запроса, неспасённые запросы и новые поля usage-records."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_gateway_core.api.v1 import stats as stats_module
from llm_gateway_core.api.v1.request_trace import request_trace_router
from llm_gateway_core.db.fallback_events_db import FallbackEventsDB
from llm_gateway_core.db.tokens_usage_db import TokensUsageDB
from llm_gateway_core.middleware.auth import (
    ROLE_USER,
    SESSION_COOKIE_NAME,
    ApiKeyAuthMiddleware,
    create_authenticated_session,
)
from llm_gateway_core.middleware.runtime_snapshot import RuntimeSnapshotMiddleware
from llm_gateway_core.services.active_requests import ActiveRequestsRegistry
from tests.runtime_test_support import installed_runtime

MASTER = {"Authorization": "Bearer test-gateway-key"}


class _FakeApiKeysDB:
    def get_by_id(self, key_id: int):
        return SimpleNamespace(
            id=key_id, name=f"key-{key_id}", disabled=False, budget_usd=None,
            spent_usd=0.0, budget_period="none", last_used_at=None,
        )

    def list_all(self):
        return []


class RequestTraceApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.registry = ActiveRequestsRegistry()
        self.addCleanup(self._tmp.cleanup)
        db_dir = Path(self._tmp.name)
        with patch("llm_gateway_core.db.tokens_usage_db.resolve_db_dir", return_value=db_dir):
            self.usage_db = TokensUsageDB("trace_test.db")
        with patch("llm_gateway_core.db.fallback_events_db.resolve_db_dir", return_value=db_dir):
            self.events_db = FallbackEventsDB("trace_test.db")
        # req-ok: попытка 1 упала, 2 успешна (ключ 7); req-fail: все упали (ключ 7);
        # req-other: все упали (ключ 11)
        self._event("req-ok", 1, "openai", "gpt-a", False, 7, error_type="http_429", error_message="slow down", fp="fp-1", cost_usd=0.012)
        self._event("req-ok", 2, "anthropic", "claude-b", True, 7, fp="fp-2")
        self._event("req-fail", 1, "openai", "gpt-a", False, 7, error_type="http_500", error_message="boom1", fp="fp-1")
        self._event("req-fail", 2, "anthropic", "claude-b", False, 7, error_type="timeout", error_message="boom2", fp="fp-2")
        self._event("req-other", 1, "openai", "gpt-a", False, 11, error_type="http_500", error_message="x", fp="fp-3")

    def _event(self, rid, n, provider, model, ok, key_id, *, error_type=None, error_message=None, fp=None, cost_usd=None):
        self.events_db.insert_event(
            rid, "llmgateway/fast", n, provider, model, ok, error_type, error_message,
            100 * n, operation="chat", api_key_id=key_id, upstream_key_fingerprint=fp, cost_usd=cost_usd,
        )

    def _seed_usage(self, request_id: str, key_id: int, **extra):
        values = {
            "timestamp": "2026-07-01T10:00:00+00:00", "duration_ms": 200, "prompt_tokens": 10,
            "completion_tokens": 20, "total_tokens": 30, "cost": 0.5, "gateway_model": "g",
            "operation": "chat", "model": "m", "provider": "p", "request_id": request_id,
            "api_key_id": key_id, "ttft_ms": 80, "fallback_depth": 1, "cost_unavailable": 0,
            "client_ip": "10.0.0.5", "client_user_agent": "curl/8", "reasoning_tokens": 3,
            "cached_tokens": 4, "is_estimated": 1,
        }
        values.update(extra)
        conn = sqlite3.connect(self.usage_db.db_path)
        try:
            cols = ", ".join(values)
            conn.execute(
                f"INSERT INTO tokens_usage ({cols}) VALUES ({', '.join('?' * len(values))})",
                list(values.values()),
            )
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def _client(self, valid_key_id: int = 7):
        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            async with installed_runtime(
                app, tokens_usage_db=self.usage_db, fallback_events_db=self.events_db,
                api_keys_db=_FakeApiKeysDB(), active_requests_registry=self.registry,
            ):
                yield

        app = FastAPI(lifespan=lifespan)
        app.include_router(stats_module.stats_router, prefix="/v1")
        app.include_router(request_trace_router, prefix="/v1")
        app.add_middleware(RuntimeSnapshotMiddleware)
        app.add_middleware(ApiKeyAuthMiddleware)
        with patch("llm_gateway_core.middleware.auth.settings.gateway_api_key", "test-gateway-key"):
            with TestClient(app) as client:
                yield client

    def _as_user(self, client, key_id: int):
        client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session(role=ROLE_USER, key_id=key_id))

    def test_master_gets_attempts_sorted_with_fingerprint(self):
        with self._client() as client:
            response = client.get("/v1/api/requests/req-ok/attempts", headers=MASTER)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["request_id"], "req-ok")
        self.assertEqual([a["attempt_number"] for a in body["attempts"]], [1, 2])
        first = body["attempts"][0]
        self.assertEqual(
            set(first),
            {"attempt_number", "timestamp", "gateway_model", "provider", "model", "success",
             "error_type", "error_message", "duration_ms", "operation", "upstream_key_fingerprint", "cost_usd"},
        )
        self.assertEqual(first["cost_usd"], 0.012)
        self.assertIsNone(body["attempts"][1]["cost_usd"])
        self.assertFalse(first["success"])
        self.assertEqual(first["error_type"], "http_429")
        self.assertEqual(first["upstream_key_fingerprint"], "fp-1")
        self.assertTrue(body["attempts"][1]["success"])

    def test_unknown_request_returns_404(self):
        with self._client() as client:
            response = client.get("/v1/api/requests/nope/attempts", headers=MASTER)
        self.assertEqual(response.status_code, 404)

    def test_user_sees_own_attempts_without_fingerprint_and_not_foreign(self):
        with self._client() as client:
            self._as_user(client, 7)
            own = client.get("/v1/api/requests/req-ok/attempts")
            foreign = client.get("/v1/api/requests/req-other/attempts")
        self.assertEqual(own.status_code, 200)
        self.assertEqual(len(own.json()["attempts"]), 2)
        self.assertTrue(all(a["upstream_key_fingerprint"] is None for a in own.json()["attempts"]))
        self.assertEqual(foreign.status_code, 404)

    def test_failed_requests_lists_only_unrescued_with_last_error(self):
        with self._client() as client:
            response = client.get("/v1/api/failed-requests", headers=MASTER)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["total"], 2)
        by_id = {item["request_id"]: item for item in body["items"]}
        self.assertEqual(set(by_id), {"req-fail", "req-other"})
        item = by_id["req-fail"]
        self.assertEqual(item["attempts"], 2)
        self.assertEqual(item["last_error_type"], "timeout")
        self.assertEqual(item["last_error_message"], "boom2")
        self.assertEqual(item["total_duration_ms"], 300)
        self.assertEqual(item["gateway_model"], "llmgateway/fast")
        self.assertEqual(item["api_key_id"], 7)
        self.assertIn("first_timestamp", item)
        self.assertIn("last_timestamp", item)

    def test_failed_requests_filters_and_pagination(self):
        with self._client() as client:
            by_key = client.get("/v1/api/failed-requests?api_key_id=11", headers=MASTER).json()
            by_provider = client.get("/v1/api/failed-requests?provider=anthropic", headers=MASTER).json()
            by_rid = client.get("/v1/api/failed-requests?request_id=OTHER", headers=MASTER).json()
            future = client.get("/v1/api/failed-requests?since=2099-01-01T00:00:00Z", headers=MASTER).json()
            page = client.get("/v1/api/failed-requests?limit=1&offset=1", headers=MASTER).json()
            bad = client.get("/v1/api/failed-requests?since=junk", headers=MASTER)
        self.assertEqual([i["request_id"] for i in by_key["items"]], ["req-other"])
        self.assertEqual([i["request_id"] for i in by_provider["items"]], ["req-fail"])
        self.assertEqual([i["request_id"] for i in by_rid["items"]], ["req-other"])
        self.assertEqual(future["total"], 0)
        self.assertEqual((page["total"], len(page["items"])), (2, 1))
        self.assertEqual(page["items"][0]["request_id"], "req-fail")  # last_timestamp DESC: req-other новее
        self.assertEqual(bad.status_code, 400)

    def test_failed_requests_since_window_and_operation_model_filters(self):
        self._event("req-old", 1, "openai", "gpt-a", False, 7, error_type="http_500", error_message="old")
        conn = sqlite3.connect(self.events_db.db_path)
        conn.execute("UPDATE fallback_events SET timestamp = '2020-01-01T00:00:00+00:00' WHERE request_id = 'req-old'")
        conn.commit()
        conn.close()
        with self._client() as client:
            default = client.get("/v1/api/failed-requests", headers=MASTER).json()
            explicit = client.get("/v1/api/failed-requests?since=2019-01-01T00:00:00Z", headers=MASTER).json()
            included = client.get("/v1/api/failed-requests?since=2020-01-01T00:00:00Z", headers=MASTER).json()
            by_model = client.get("/v1/api/failed-requests?model=gpt-a&operation=chat", headers=MASTER).json()
            nothing = client.get("/v1/api/failed-requests?operation=embeddings", headers=MASTER).json()
        # по умолчанию окно 7 дней: старый запрос не виден, ответ сообщает фактический since
        self.assertNotIn("req-old", [i["request_id"] for i in default["items"]])
        self.assertIn("since", default)
        self.assertEqual(explicit["total"], 3)
        self.assertIn("req-old", [i["request_id"] for i in explicit["items"]])
        self.assertIn("req-old", [i["request_id"] for i in included["items"]])
        self.assertEqual({i["request_id"] for i in by_model["items"]}, {"req-fail", "req-other"})
        self.assertEqual(nothing["total"], 0)

    def test_failed_requests_exclude_running_requests(self):
        self.registry.start(request_id="req-fail", path="/v1/chat/completions", api_key_id=7)
        with self._client() as client:
            during = client.get("/v1/api/failed-requests", headers=MASTER).json()
            self.registry.finish("req-fail")
            after = client.get("/v1/api/failed-requests", headers=MASTER).json()
        self.assertEqual([i["request_id"] for i in during["items"]], ["req-other"])
        self.assertEqual(during["total"], 1)
        self.assertEqual(after["total"], 2)

    def test_user_failed_requests_scoped_and_no_key_id(self):
        with self._client() as client:
            self._as_user(client, 7)
            body = client.get("/v1/api/failed-requests?api_key_id=11").json()
        self.assertEqual([i["request_id"] for i in body["items"]], ["req-fail"])
        self.assertNotIn("api_key_id", body["items"][0])

    def test_usage_records_new_fields_and_totals(self):
        self._seed_usage("req-u1", 7)
        self._seed_usage("req-u2", 7, duration_ms=400, cost=1.0)
        self._seed_usage("req-u3", 11)
        with self._client() as client:
            master = client.get("/v1/api/usage-records?api_key_id=7", headers=MASTER).json()
            self._as_user(client, 7)
            user = client.get("/v1/api/usage-records").json()
        record = master["records"][0]
        self.assertEqual(record["ttft_ms"], 80)
        self.assertEqual(record["fallback_depth"], 1)
        self.assertEqual(record["cost_unavailable"], 0)
        self.assertEqual(record["client_ip"], "10.0.0.5")
        self.assertEqual(record["client_user_agent"], "curl/8")
        self.assertEqual(record["reasoning_tokens"], 3)
        self.assertEqual(master["totals"], {
            "count": 2, "prompt_tokens": 20, "completion_tokens": 40,
            "cost": 1.5, "avg_duration_ms": 300,
        })
        self.assertEqual(user["totals"]["count"], 2)
        self.assertNotIn("client_ip", user["records"][0])
        self.assertEqual(user["records"][0]["client_user_agent"], "curl/8")

    def test_totals_empty_filter(self):
        with self._client() as client:
            body = client.get("/v1/api/usage-records?provider=nothing", headers=MASTER).json()
        self.assertEqual(body["totals"]["count"], 0)
        self.assertIsNone(body["totals"]["avg_duration_ms"])


if __name__ == "__main__":
    unittest.main()
