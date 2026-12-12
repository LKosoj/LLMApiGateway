import asyncio
import os
import sqlite3
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, UTC
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from llm_gateway_core.api.v1 import stats as stats_module
from llm_gateway_core.config.loader import ConfigLoader, ProviderDetails
from llm_gateway_core.db.tokens_usage_db import TokensUsageDB
from llm_gateway_core.middleware.auth import (
    ROLE_USER,
    SESSION_COOKIE_NAME,
    ApiKeyAuthMiddleware,
    create_authenticated_session,
)
from llm_gateway_core.middleware.runtime_snapshot import RuntimeSnapshotMiddleware
from llm_gateway_core.services.accounting import (
    ACCOUNTING_EVENT_VERSION,
    AccountingEvent,
    AccountingEventKind,
    AccountingUsage,
    CostSource,
)
from llm_gateway_core.services.active_requests import ActiveRequestsRegistry
from llm_gateway_core.services.upstream_routing_state import CircuitBreakerSettings, fingerprint_api_key
from tests.runtime_test_support import installed_runtime


class _FakeTokensUsageDB:
    def __init__(
        self,
        *,
        native_costs: dict[str, float] | None = None,
        previous_native_costs: dict[str, float] | None = None,
    ):
        self.calls: list[tuple[int, int, object]] = []
        self.count_calls: list[object] = []
        self.aggregated_calls: list[tuple[str, object, object, object]] = []
        self.dashboard_calls: list[dict] = []
        self.dashboard_summary_calls: list[dict] = []
        self.lifetime_calls = 0
        self.native_costs = native_costs
        self.previous_native_costs = previous_native_costs
        self.records = [
            {"id": 1, "model": "m1", "operation": "chat"},
            {"id": 2, "model": "m2", "operation": "embeddings"},
            {"id": 3, "model": "m3", "operation": "rerank"},
        ]
        self.aggregated = [
            {
                "time_period": "2026-03-15",
                "gateway_model": "gateway-model",
                "operation": "embeddings",
                "provider": "devbox",
                "model": "zai.glm-5",
                "completion_tokens": 30,
                "reasoning_tokens": 7,
                "total_tokens": 42,
            }
        ]

    async def get_latest_usage_records(
        self,
        limit: int = 25,
        offset: int = 0,
        *,
        api_key_id=None,
        provider=None,
        model=None,
        operation=None,
        request_id=None,
        since=None,
    ):
        self.calls.append((limit, offset, api_key_id))
        return self.records[offset:offset + limit]

    async def get_total_records_count(
        self,
        *,
        api_key_id=None,
        provider=None,
        model=None,
        operation=None,
        request_id=None,
        since=None,
    ):
        self.count_calls.append(api_key_id)
        return len(self.records)

    async def get_usage_records_totals(self, **kwargs):
        return {"count": len(self.records), "prompt_tokens": 0, "completion_tokens": 0,
                "cost": 0, "avg_duration_ms": None}

    async def get_aggregated_usage(self, period: str, start_date=None, end_date=None, *, api_key_id=None):
        self.aggregated_calls.append((period, start_date, end_date, api_key_id))
        return self.aggregated

    async def get_dashboard_usage(self, period: str, start_date, end_date, **kwargs):
        self.dashboard_calls.append(
            {"period": period, "start_date": start_date, "end_date": end_date, **kwargs}
        )
        summary = {
            "requests": 2,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
            "reasoning_tokens": 3,
            "cached_tokens": 4,
            "cost": 0.06,
            "cost_saved": 0.01,
            "estimated_count": 1,
            "avg_duration_ms": 150,
            "max_duration_ms": 250,
            "duration_p50_ms": 140,
            "duration_p95_ms": 240,
            "ttft_avg_ms": 80,
            "ttft_max_ms": 120,
            "ttft_p50_ms": 75,
            "ttft_p95_ms": 115,
        }
        if self.native_costs:
            summary["native_costs"] = dict(self.native_costs)
        return {
            "summary": summary,
            "series": [{"time_period": "2026-05-31", "requests": 2, "total_tokens": 30, "cost": 0.06}],
            "breakdowns": {
                "operations": [{"label": "chat", "requests": 2, "total_tokens": 30, "cost": 0.06}],
                "gateway_models": [{"label": "gateway-model", "requests": 2, "total_tokens": 30, "cost": 0.06}],
                "providers": [{"label": "openrouter", "requests": 2, "total_tokens": 30, "cost": 0.06}],
                "resolved_targets": [{"label": "openrouter / qwen", "provider": "openrouter", "model": "qwen", "requests": 2}],
                "x_titles": [{"label": "tgBot", "requests": 2, "total_tokens": 30, "cost": 0.06}],
                "api_keys": [{"label": str(kwargs.get("api_key_id") or "unattributed"), "requests": 2}],
                "upstream_keys": [{"label": "fp-1", "requests": 2}],
            },
            "recent_records": [
                {
                    "id": 42,
                    "timestamp": "2026-05-31T00:00:00+00:00",
                    "model": "qwen",
                    "x_title": "tgBot",
                    "upstream_key_fingerprint": "fp-1",
                }
            ],
        }

    async def get_dashboard_usage_summary(self, start_date, end_date, **kwargs):
        self.dashboard_summary_calls.append(
            {"start_date": start_date, "end_date": end_date, **kwargs}
        )
        summary = {
            "requests": 2,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
            "reasoning_tokens": 3,
            "cached_tokens": 4,
            "cost": 0.06,
            "cost_saved": 0.01,
            "estimated_count": 1,
            "avg_duration_ms": 150,
            "max_duration_ms": 250,
            "duration_p50_ms": 140,
            "duration_p95_ms": 240,
            "ttft_avg_ms": 80,
            "ttft_max_ms": 120,
            "ttft_p50_ms": 75,
            "ttft_p95_ms": 115,
        }
        if self.previous_native_costs:
            summary["native_costs"] = dict(self.previous_native_costs)
        return summary

    async def get_dashboard_filter_options(self, start_date, end_date, **kwargs):
        return {
            "operations": ["chat"],
            "gateway_models": ["gateway-model"],
            "providers": ["openrouter"],
            "models": ["qwen"],
            "upstream_keys": ["fp-1"],
            "usage_sources": ["provider"],
            "x_titles": ["tgBot"],
        }

    async def get_lifetime_totals(self):
        self.lifetime_calls += 1
        return {
            "requests": 1000,
            "prompt_tokens": 50000,
            "completion_tokens": 25000,
            "total_tokens": 75000,
            "cost": 1.23,
            "cost_saved": 0.5,
            "first_event_at": "2026-01-01T00:00:00+00:00",
        }

    def cleanup_old_records(self, retention_days: int = 180):
        return None


class _FakeFallbackEventsDB:
    def __init__(self):
        self.upstream_calls: list[tuple[str, object, object, object]] = []
        self.dashboard_calls: list[dict] = []
        self.dashboard_summary_calls: list[dict] = []
        self.upstream_rows = [
            {
                "time_period": "2026-05-20",
                "gateway_model": "llmgateway/free-stack",
                "operation": "chat",
                "provider": "openrouter",
                "model": "deepseek/deepseek-r1:free",
                "upstream_key_fingerprint": "abc123",
                "attempts": 3,
                "successes": 2,
                "errors": 1,
                "success_rate": 66.6667,
                "avg_duration_ms": 1200,
                "max_duration_ms": 1800,
            }
        ]

    async def get_upstream_stats(self, period: str, start_date=None, end_date=None, *, api_key_id=None):
        self.upstream_calls.append((period, start_date, end_date, api_key_id))
        return self.upstream_rows

    async def get_dashboard_fallback(self, period: str, start_date, end_date, **kwargs):
        self.dashboard_calls.append(
            {"period": period, "start_date": start_date, "end_date": end_date, **kwargs}
        )
        return {
            "summary": {
                "attempts": 3,
                "successes": 2,
                "errors": 1,
                "success_rate": 66.67,
                "avg_duration_ms": 120,
                "max_duration_ms": 300,
            },
            "requests": {"total": 2, "rescued": 1, "failed": 0},
            "series": [{"time_period": "2026-05-31", "attempts": 3, "successes": 2, "errors": 1}],
            "error_types": [{"label": "http_429", "errors": 1}],
            "upstream": [{"label": "openrouter / qwen", "provider": "openrouter", "model": "qwen", "upstream_key_fingerprint": "fp-1", "attempts": 3}],
            "providers": [{"label": "openrouter", "attempts": 3, "successes": 2, "errors": 1, "success_rate": 66.67}],
            "targets": [{"label": "openrouter / qwen", "attempts": 3, "successes": 2, "errors": 1, "success_rate": 66.67}],
        }

    async def get_dashboard_fallback_summary(
        self, start_date, end_date, *, include_requests: bool = True, **kwargs
    ):
        self.dashboard_summary_calls.append(
            {
                "start_date": start_date,
                "end_date": end_date,
                "include_requests": include_requests,
                **kwargs,
            }
        )
        result = {
            "summary": {
                "attempts": 3,
                "successes": 2,
                "errors": 1,
                "success_rate": 66.67,
                "avg_duration_ms": 120,
                "max_duration_ms": 300,
            },
        }
        if include_requests:
            result["requests"] = {"total": 2, "rescued": 1, "failed": 0}
        return result

    def cleanup_old_records(self, retention_days: int = 180):
        return None


class _FakeApiKeysDB:
    def __init__(self, valid_key_id: int):
        self.valid_key_id = valid_key_id

    def get_by_id(self, key_id: int):
        if key_id == self.valid_key_id:
            return SimpleNamespace(
                id=key_id,
                name=f"key-{key_id}",
                disabled=False,
                budget_usd=None,
                spent_usd=0.0,
                budget_period="none",
                last_used_at=None,
            )
        return None

    def list_all(self):
        record = self.get_by_id(self.valid_key_id)
        return [record] if record is not None else []


class _FakeRejectionsDB:
    def __init__(self):
        self.dashboard_calls: list[dict] = []

    async def get_dashboard_rejections(self, period: str, start_date, end_date, **kwargs):
        self.dashboard_calls.append(
            {"period": period, "start_date": start_date, "end_date": end_date, **kwargs}
        )
        return {
            "summary": {"rejections": 1},
            "series": [{"time_period": "2026-05-31", "rejections": 1}],
            "categories": [{"label": "rate_limited", "rejections": 1}],
            "status_codes": [{"label": "429", "status_code": 429, "rejections": 1}],
            "recent": [],
        }

    def cleanup_old_records(self, retention_days: int = 180):
        return None


class StatsApiPaginationTests(unittest.TestCase):
    def setUp(self):
        self._clear_caches()
        self.addCleanup(self._clear_caches)

    @staticmethod
    def _clear_caches() -> None:
        stats_module._usage_stats_cache.invalidate()
        stats_module._fallback_stats_cache.invalidate()
        stats_module._upstream_stats_cache.invalidate()
        stats_module._analytics_dashboard_cache.invalidate()

    @contextmanager
    def _client(
        self,
        fake_tokens_usage_db: _FakeTokensUsageDB,
        fake_api_keys_db: _FakeApiKeysDB | None = None,
        fake_fallback_events_db: _FakeFallbackEventsDB | None = None,
        fake_rejections_db: _FakeRejectionsDB | None = None,
        active_requests_registry: ActiveRequestsRegistry | None = None,
        config_loader: ConfigLoader | None = None,
    ):
        fallback_events_db = fake_fallback_events_db or _FakeFallbackEventsDB()
        service_overrides = {
            "tokens_usage_db": fake_tokens_usage_db,
            "fallback_events_db": fallback_events_db,
            "rejections_db": fake_rejections_db or _FakeRejectionsDB(),
        }
        if fake_api_keys_db is not None:
            service_overrides["api_keys_db"] = fake_api_keys_db
        if active_requests_registry is not None:
            service_overrides["active_requests_registry"] = active_requests_registry

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            async with installed_runtime(app, config_loader=config_loader, **service_overrides):
                yield

        app = FastAPI(lifespan=lifespan)
        app.include_router(stats_module.stats_router, prefix="/v1")
        app.add_middleware(RuntimeSnapshotMiddleware)
        app.add_middleware(ApiKeyAuthMiddleware)

        with patch(
            "llm_gateway_core.middleware.auth.settings.gateway_api_key",
            "test-gateway-key",
        ):
            with TestClient(app) as client:
                yield client

    def test_usage_records_returns_400_for_negative_limit_and_offset(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            negative_limit_response = client.get(
                "/v1/api/usage-records?limit=-1",
                headers={"Authorization": "Bearer test-gateway-key"},
            )
            negative_offset_response = client.get(
                "/v1/api/usage-records?offset=-1",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(negative_limit_response.status_code, 400)
        self.assertEqual(negative_offset_response.status_code, 400)
        self.assertEqual(fake_tokens_usage_db.calls, [])

    def test_usage_records_returns_400_when_limit_exceeds_maximum(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            response = client.get(
                "/v1/api/usage-records?limit=1000",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(fake_tokens_usage_db.calls, [])

    def test_usage_records_accepts_maximum_valid_limit(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            response = client.get(
                "/v1/api/usage-records?limit=100&offset=0",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["records"],
            [
                {**record, "status": "completed"}
                for record in fake_tokens_usage_db.records
            ],
        )
        self.assertEqual(response.json()["total_records"], 3)
        self.assertEqual(fake_tokens_usage_db.calls, [(100, 0, None)])

    def test_usage_records_without_authenticated_role_fails_closed(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            async with installed_runtime(app, tokens_usage_db=fake_tokens_usage_db):
                yield

        app = FastAPI(lifespan=lifespan)
        app.include_router(stats_module.stats_router, prefix="/v1")

        with TestClient(app) as client:
            response = client.get("/v1/api/usage-records")

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], "Authenticated API key role is not recognized.")
        self.assertEqual(fake_tokens_usage_db.calls, [])

    def test_usage_stats_include_gateway_model_in_aggregated_payload(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            response = client.get(
                "/v1/api/usage-stats/day",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), fake_tokens_usage_db.aggregated)
        self.assertEqual(len(fake_tokens_usage_db.aggregated_calls), 1)
        period, start_date, end_date, api_key_id = fake_tokens_usage_db.aggregated_calls[0]
        self.assertEqual(period, "day")
        self.assertIs(start_date.tzinfo, UTC)
        self.assertIs(end_date.tzinfo, UTC)
        self.assertIsNone(api_key_id)
        self.assertEqual(response.json()[0]["operation"], "embeddings")
        self.assertEqual(response.json()[0]["completion_tokens"], 30)
        self.assertEqual(response.json()[0]["reasoning_tokens"], 7)

    def test_usage_records_call_async_db_methods_directly(self):
        """Verify that the handler calls async DB methods (no thread offloading)."""
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            response = client.get(
                "/v1/api/usage-records?limit=2&offset=1",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_tokens_usage_db.calls, [(2, 1, None)])

    def test_usage_records_include_running_requests_before_completed_records(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        active_requests = ActiveRequestsRegistry()
        active_requests.start(
            request_id="req-running",
            path="/v1/chat/completions",
            api_key_id=7,
            gateway_model="llmgateway/qwen",
            operation="chat",
        )
        active_requests.update(
            "req-running",
            provider="openrouter",
            model="qwen/qwen3",
            upstream_key_fingerprint="fp-upstream",
            prompt_tokens=42,
            total_tokens=42,
            is_estimated=True,
        )

        with self._client(
            fake_tokens_usage_db,
            active_requests_registry=active_requests,
        ) as client:
            response = client.get(
                "/v1/api/usage-records?limit=2&offset=0&api_key_id=7",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["total_records"], 4)
        self.assertEqual(payload["records"][0]["id"], "active:req-running")
        self.assertEqual(payload["records"][0]["status"], "running")
        self.assertEqual(payload["records"][0]["gateway_model"], "llmgateway/qwen")
        self.assertEqual(payload["records"][0]["provider"], "openrouter")
        self.assertEqual(payload["records"][0]["model"], "qwen/qwen3")
        self.assertEqual(payload["records"][0]["upstream_key_fingerprint"], "fp-upstream")
        self.assertEqual(payload["records"][0]["prompt_tokens"], 42)
        self.assertEqual(payload["records"][0]["total_tokens"], 42)
        self.assertTrue(payload["records"][0]["is_estimated"])
        self.assertEqual(payload["records"][1]["status"], "completed")
        self.assertEqual(fake_tokens_usage_db.calls, [(1, 0, 7)])
        self.assertEqual(fake_tokens_usage_db.count_calls, [7])

    def test_usage_records_pagination_offsets_past_running_requests(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        active_requests = ActiveRequestsRegistry()
        active_requests.start(
            request_id="req-running",
            path="/v1/embeddings",
            api_key_id=None,
            gateway_model="gateway-embeddings",
            operation="embeddings",
        )

        with self._client(
            fake_tokens_usage_db,
            active_requests_registry=active_requests,
        ) as client:
            response = client.get(
                "/v1/api/usage-records?limit=2&offset=1",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual([record["status"] for record in response.json()["records"]], ["completed", "completed"])
        self.assertEqual(fake_tokens_usage_db.calls, [(2, 0, None)])

    def test_master_usage_records_filter_by_positive_api_key_id(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            response = client.get(
                "/v1/api/usage-records?limit=2&offset=0&api_key_id=7",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_tokens_usage_db.calls, [(2, 0, 7)])
        self.assertEqual(fake_tokens_usage_db.count_calls, [7])

    def test_master_usage_stats_ignore_api_key_id(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            response = client.get(
                "/v1/api/usage-stats/month?api_key_id=7",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(fake_tokens_usage_db.aggregated_calls), 1)
        self.assertIsNone(fake_tokens_usage_db.aggregated_calls[0][3])

    def test_master_usage_filter_ignores_non_positive_api_key_id(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            response = client.get(
                "/v1/api/usage-records?api_key_id=0",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_tokens_usage_db.calls, [(25, 0, None)])
        self.assertEqual(fake_tokens_usage_db.count_calls, [None])

    def test_virtual_key_usage_filter_ignores_requested_api_key_id(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db, _FakeApiKeysDB(valid_key_id=11)) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=11),
            )
            records_response = client.get("/v1/api/usage-records?api_key_id=999&limit=2")
            stats_response = client.get("/v1/api/usage-stats/day?api_key_id=999")

        self.assertEqual(records_response.status_code, 200)
        self.assertEqual(stats_response.status_code, 200)
        self.assertEqual(fake_tokens_usage_db.calls, [(2, 0, 11)])
        self.assertEqual(fake_tokens_usage_db.count_calls, [11])
        self.assertEqual(fake_tokens_usage_db.aggregated_calls[0][3], 11)

    def test_virtual_key_usage_filter_requires_api_key_id(self):
        request = Mock()
        request.state = SimpleNamespace(api_key_role=ROLE_USER)

        with self.assertRaises(HTTPException) as ctx:
            stats_module._effective_api_key_filter(request)

        self.assertEqual(ctx.exception.status_code, 401)

    def test_usage_stats_call_async_aggregation_directly(self):
        """Verify that the handler calls async DB aggregation method."""
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            response = client.get(
                "/v1/api/usage-stats/day",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(fake_tokens_usage_db.aggregated_calls), 1)
        self.assertEqual(fake_tokens_usage_db.aggregated_calls[0][0], "day")

    def test_master_upstream_stats_ignore_api_key_id(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()
        fake_fallback_events_db = _FakeFallbackEventsDB()

        with self._client(
            fake_tokens_usage_db,
            fake_fallback_events_db=fake_fallback_events_db,
        ) as client:
            response = client.get(
                "/v1/api/upstream-stats/day?api_key_id=7",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), fake_fallback_events_db.upstream_rows)
        self.assertEqual(len(fake_fallback_events_db.upstream_calls), 1)
        period, start_date, end_date, api_key_id = fake_fallback_events_db.upstream_calls[0]
        self.assertEqual(period, "day")
        self.assertIs(start_date.tzinfo, UTC)
        self.assertIs(end_date.tzinfo, UTC)
        self.assertIsNone(api_key_id)

    def test_upstream_stats_are_master_only(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()
        fake_fallback_events_db = _FakeFallbackEventsDB()

        with self._client(
            fake_tokens_usage_db,
            _FakeApiKeysDB(valid_key_id=11),
            fake_fallback_events_db=fake_fallback_events_db,
        ) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=11),
            )
            response = client.get("/v1/api/upstream-stats/day")

        self.assertEqual(response.status_code, 403)
        self.assertEqual(fake_fallback_events_db.upstream_calls, [])

    def test_upstream_status_returns_runtime_rows(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db) as client:
            upstream_state = client.app.state.services.upstream_routing_state
            client.app.state.upstream_routing_state = Mock()
            upstream_state.mark_health(
                "openrouter",
                "deepseek/deepseek-r1:free",
                "abc123",
                "healthy",
                None,
            )
            response = client.get(
                "/v1/api/upstream-status",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        rows = response.json()["rows"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["provider"], "openrouter")
        self.assertEqual(rows[0]["upstream_key_fingerprint"], "abc123")
        self.assertEqual(rows[0]["health_status"], "healthy")

    def test_upstream_status_rows_expose_circuit_breaker_fields(self):
        loader = ConfigLoader()
        loader.providers_config = {
            "flaky": ProviderDetails(
                baseUrl="https://flaky.example", apikey="k", circuit_breaker={"failure_threshold": 1}
            ),
            "steady": ProviderDetails(baseUrl="https://steady.example", apikey="k"),
            # The block was removed after the breaker opened: the old state is hidden.
            "unblocked": ProviderDetails(baseUrl="https://unblocked.example", apikey="k"),
        }
        with self._client(_FakeTokensUsageDB(), config_loader=loader) as client:
            upstream_state = client.app.state.services.upstream_routing_state
            settings = CircuitBreakerSettings(failure_threshold=1, window_seconds=60.0, open_seconds=30.0)
            upstream_state.mark_health("flaky", "m", "fp", "error", "HTTP 502")
            upstream_state.mark_health("steady", "m", "fp", "healthy", None)
            upstream_state.mark_health("unblocked", "m", "fp", "error", "HTTP 502")
            upstream_state.circuit_record("flaky", settings, failed=True, probe=False, error_detail="502")
            upstream_state.circuit_record("unblocked", settings, failed=True, probe=False, error_detail="502")
            response = client.get(
                "/v1/api/upstream-status",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        rows = {row["provider"]: row for row in response.json()["rows"]}
        self.assertEqual(rows["flaky"]["circuit_state"], "open")
        self.assertGreater(rows["flaky"]["circuit_open_remaining_seconds"], 0)
        self.assertIsNone(rows["steady"]["circuit_state"])
        self.assertIsNone(rows["unblocked"]["circuit_state"])
        self.assertEqual(rows["unblocked"]["circuit_recent_failures"], 0)

    def test_upstream_pause_api_resolves_saved_keys_and_pauses_then_resumes(self):
        loader = ConfigLoader()
        loader.providers_config = {"provider": ProviderDetails(
            baseUrl="https://provider.example", apikey="direct-secret",
            upstream_key_pools={"main": {"keys": [{"apikey": "pool-secret"}]}},
        )}
        headers = {"Authorization": "Bearer test-gateway-key"}
        target = {"provider": "provider", "upstream_key_fingerprint": fingerprint_api_key("pool-secret")}
        with self._client(_FakeTokensUsageDB(), config_loader=loader) as client:
            state = client.app.state.services.upstream_routing_state
            listed = client.get("/v1/admin/upstream-pauses", headers=headers)
            self.assertEqual(listed.status_code, 200)
            self.assertIn(target, listed.json()["targets"])
            self.assertNotIn("direct-secret", listed.text)
            self.assertNotIn("pool-secret", listed.text)
            paused = client.post("/v1/admin/upstream-pauses", headers=headers, json={
                **target, "duration_seconds": 1800, "reason": "maintenance",
            })
            self.assertEqual(paused.status_code, 200)
            self.assertEqual(paused.json()["pauses"][0]["reason"], "maintenance")
            self.assertFalse(state.select_key("provider", "future-model", ["pool-secret"]).available)
            self.assertTrue(state.select_key("provider", "future-model", ["direct-secret"]).available)
            resumed = client.post("/v1/admin/upstream-pauses/resume", headers=headers, json=target)
            self.assertEqual(resumed.status_code, 200)
            self.assertEqual(resumed.json(), {"pauses": []})
            self.assertTrue(state.select_key("provider", "future-model", ["pool-secret"]).available)

    def test_upstream_pause_api_rejects_invalid_input_and_unknown_keys(self):
        headers = {"Authorization": "Bearer test-gateway-key"}
        target = {"provider": "unknown", "upstream_key_fingerprint": "unknown"}
        with self._client(_FakeTokensUsageDB()) as client:
            for extra in ({"duration_seconds": 0, "reason": "maintenance"},
                          {"duration_seconds": 60, "reason": "   "},
                          {"duration_seconds": 1.5, "reason": "maintenance"},
                          {"duration_seconds": 60, "reason": "maintenance", "ttl": 5}):
                with self.subTest(extra=extra):
                    response = client.post("/v1/admin/upstream-pauses", headers=headers, json={**target, **extra})
                    self.assertEqual(response.status_code, 422)
            unknown = client.post("/v1/admin/upstream-pauses", headers=headers, json={
                **target, "duration_seconds": 60, "reason": "maintenance",
            })
            self.assertEqual(unknown.status_code, 404)
            self.assertEqual(client.app.state.services.upstream_routing_state.get_manual_pauses(), [])

    def test_upstream_pause_api_is_master_only(self):
        with self._client(_FakeTokensUsageDB(), _FakeApiKeysDB(valid_key_id=11)) as client:
            client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session(role=ROLE_USER, key_id=11))
            for method, path in (("GET", "/v1/admin/upstream-pauses"),
                                 ("POST", "/v1/admin/upstream-pauses"),
                                 ("POST", "/v1/admin/upstream-pauses/resume")):
                with self.subTest(method=method, path=path):
                    self.assertEqual(client.request(method, path).status_code, 403)

    def test_master_usage_dashboard_applies_filters_without_raw_keys(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()
        fake_fallback_events_db = _FakeFallbackEventsDB()
        fake_rejections_db = _FakeRejectionsDB()

        active_requests = ActiveRequestsRegistry()
        active_requests.start(
            request_id="req-running",
            path="/v1/chat/completions",
            api_key_id=7,
            gateway_model="gateway-model",
            operation="chat",
            x_title="tgBot",
        )
        active_requests.update("req-running", provider="openrouter", model="qwen")

        with self._client(
            fake_tokens_usage_db,
            _FakeApiKeysDB(valid_key_id=7),
            fake_fallback_events_db=fake_fallback_events_db,
            fake_rejections_db=fake_rejections_db,
            active_requests_registry=active_requests,
        ) as client:
            response = client.get(
                "/v1/api/analytics-dashboard"
                "?range=7d&bucket=day&api_key_id=7&operation=chat"
                "&gateway_model=gateway-model&provider=openrouter&model=qwen"
                "&upstream_key_fingerprint=fp-1&usage_source=provider&x_title=tgBot&estimated=true&cost_source=upstream",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["scope"]["role"], "master")
        self.assertFalse(payload["scope"]["can_filter_keys"])
        self.assertIsNone(payload["filters"]["api_key_id"])
        self.assertEqual(payload["filters"]["api_key_scope"], "all")
        self.assertEqual(payload["filters"]["operation"], "chat")
        self.assertEqual(payload["filters"]["x_title"], "tgBot")
        self.assertEqual(payload["totals"]["requests"], 2)
        self.assertEqual(payload["totals"]["active_requests"], 0)
        self.assertEqual(payload["totals"]["fallback_attempts"], 3)
        self.assertEqual(payload["totals"]["rejections"], 0)
        self.assertEqual(len(payload["warnings"]), 1)
        self.assertEqual(payload["breakdowns"]["api_keys"][0]["api_key_name"], "Unattributed")
        self.assertEqual(payload["breakdowns"]["x_titles"][0]["label"], "tgBot")
        self.assertEqual(payload["recent_records"][0]["x_title"], "tgBot")
        self.assertEqual(payload["filter_options"]["api_keys"][0]["name"], "key-7")
        self.assertEqual(payload["filter_options"]["x_titles"], ["tgBot"])
        self.assertNotIn("api_key", payload["filter_options"]["api_keys"][0])
        self.assertNotIn("raw_api_key", str(payload))

        usage_call = fake_tokens_usage_db.dashboard_calls[0]
        self.assertEqual(usage_call["period"], "day")
        self.assertIsNone(usage_call["api_key_id"])
        self.assertEqual(usage_call["operation"], "chat")
        self.assertEqual(usage_call["upstream_key_fingerprint"], "fp-1")
        self.assertEqual(usage_call["usage_source"], "provider")
        self.assertEqual(usage_call["x_title"], "tgBot")
        self.assertTrue(usage_call["is_estimated"])
        self.assertEqual(usage_call["cost_source"], "upstream")
        self.assertIsNone(fake_fallback_events_db.dashboard_calls[0]["api_key_id"])
        self.assertEqual(fake_rejections_db.dashboard_calls, [])

    def test_analytics_dashboard_totals_include_ttft_and_percentile_fields(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(
            fake_tokens_usage_db,
            _FakeApiKeysDB(valid_key_id=7),
        ) as client:
            response = client.get(
                "/v1/api/analytics-dashboard?range=7d&bucket=day",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        totals = response.json()["totals"]
        self.assertEqual(totals["duration_p50_ms"], 140)
        self.assertEqual(totals["duration_p95_ms"], 240)
        self.assertEqual(totals["ttft_avg_ms"], 80)
        self.assertEqual(totals["ttft_max_ms"], 120)
        self.assertEqual(totals["ttft_p50_ms"], 75)
        self.assertEqual(totals["ttft_p95_ms"], 115)

    def test_analytics_dashboard_includes_lifetime_and_fallback_outcomes(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()
        fake_fallback_events_db = _FakeFallbackEventsDB()

        with self._client(
            fake_tokens_usage_db,
            _FakeApiKeysDB(valid_key_id=7),
            fake_fallback_events_db=fake_fallback_events_db,
        ) as client:
            response = client.get(
                "/v1/api/analytics-dashboard?range=7d&bucket=day",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(fake_tokens_usage_db.lifetime_calls, 1)
        self.assertEqual(payload["lifetime"]["requests"], 1000)
        self.assertEqual(payload["lifetime"]["first_event_at"], "2026-01-01T00:00:00+00:00")
        provider_row = payload["breakdowns"]["providers"][0]
        self.assertEqual(provider_row["fallback_attempts"], 3)
        self.assertEqual(provider_row["fallback_errors"], 1)
        self.assertEqual(provider_row["fallback_success_rate"], 66.67)
        target_row = payload["breakdowns"]["resolved_targets"][0]
        self.assertEqual(target_row["fallback_attempts"], 3)
        # Outcome lists are merged into breakdowns, not exposed via reliability.
        self.assertNotIn("providers", payload["reliability"]["fallback"])
        self.assertNotIn("targets", payload["reliability"]["fallback"])

    def test_virtual_key_usage_dashboard_forces_own_scope(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()
        fake_fallback_events_db = _FakeFallbackEventsDB()

        with self._client(
            fake_tokens_usage_db,
            _FakeApiKeysDB(valid_key_id=11),
            fake_fallback_events_db=fake_fallback_events_db,
        ) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=11),
            )
            response = client.get("/v1/api/analytics-dashboard?api_key_id=999&range=24h")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["scope"]["role"], "user")
        self.assertEqual(payload["scope"]["api_key_id"], 11)
        self.assertFalse(payload["scope"]["can_filter_keys"])
        self.assertEqual(payload["filters"]["bucket"], "hour")
        self.assertEqual(payload["breakdowns"]["api_keys"], [])
        self.assertEqual(payload["breakdowns"]["upstream_keys"], [])
        self.assertEqual(payload["filter_options"]["api_keys"], [])
        self.assertEqual(payload["filter_options"]["upstream_keys"], [])
        self.assertEqual(payload["reliability"]["fallback"]["error_types"], [])
        self.assertEqual(payload["reliability"]["fallback"]["upstream"], [])
        self.assertIsNone(payload["lifetime"])
        self.assertEqual(fake_tokens_usage_db.lifetime_calls, 0)
        self.assertNotIn("upstream_key_fingerprint", payload["recent_records"][0])
        self.assertEqual(fake_tokens_usage_db.dashboard_calls[0]["api_key_id"], 11)
        self.assertEqual(fake_fallback_events_db.dashboard_calls[0]["api_key_id"], 11)

    def test_analytics_dashboard_compares_with_the_previous_window_of_same_length(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()
        fake_fallback_events_db = _FakeFallbackEventsDB()

        with self._client(
            fake_tokens_usage_db,
            _FakeApiKeysDB(valid_key_id=7),
            fake_fallback_events_db=fake_fallback_events_db,
        ) as client:
            response = client.get(
                "/v1/api/analytics-dashboard?range=24h&compare=previous&provider=openrouter&model=qwen",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(fake_tokens_usage_db.dashboard_calls), 1)
        self.assertEqual(len(fake_tokens_usage_db.dashboard_summary_calls), 1)
        current_usage = fake_tokens_usage_db.dashboard_calls[0]
        previous_usage = fake_tokens_usage_db.dashboard_summary_calls[0]
        self.assertEqual(previous_usage["end_date"], current_usage["start_date"])
        self.assertEqual(
            current_usage["start_date"] - previous_usage["start_date"],
            current_usage["end_date"] - current_usage["start_date"],
        )
        self.assertEqual(previous_usage["provider"], "openrouter")
        self.assertEqual(previous_usage["model"], "qwen")
        self.assertEqual(len(fake_fallback_events_db.dashboard_calls), 1)
        self.assertEqual(len(fake_fallback_events_db.dashboard_summary_calls), 1)
        current_fallback = fake_fallback_events_db.dashboard_calls[0]
        previous_fallback = fake_fallback_events_db.dashboard_summary_calls[0]
        self.assertEqual(previous_fallback["start_date"], previous_usage["start_date"])
        self.assertEqual(previous_fallback["end_date"], current_fallback["start_date"])
        self.assertEqual(previous_fallback["model"], "qwen")
        self.assertTrue(previous_fallback["include_requests"])
        previous = response.json()["previous"]
        self.assertEqual(
            previous["totals"],
            {
                "requests": 2,
                "total_tokens": 30,
                "cost": 0.06,
                "cost_saved": 0.01,
                "duration_p95_ms": 240,
            },
        )
        self.assertEqual(previous["fallback"]["summary"]["errors"], 1)
        self.assertEqual(previous["fallback"]["requests"], {"total": 2, "rescued": 1, "failed": 0})

    def test_analytics_dashboard_skips_the_previous_window_unless_asked(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db, _FakeApiKeysDB(valid_key_id=7)) as client:
            plain = client.get(
                "/v1/api/analytics-dashboard?range=24h",
                headers={"Authorization": "Bearer test-gateway-key"},
            )
            invalid = client.get(
                "/v1/api/analytics-dashboard?range=24h&compare=last-year",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(plain.status_code, 200)
        self.assertIsNone(plain.json()["previous"])
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(len(fake_tokens_usage_db.dashboard_calls), 1)

    def test_virtual_key_previous_window_hides_master_only_fallback_requests(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()
        fake_fallback_events_db = _FakeFallbackEventsDB()

        with self._client(
            fake_tokens_usage_db,
            _FakeApiKeysDB(valid_key_id=11),
            fake_fallback_events_db=fake_fallback_events_db,
        ) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=11),
            )
            response = client.get("/v1/api/analytics-dashboard?range=7d&compare=previous")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_tokens_usage_db.dashboard_summary_calls[0]["api_key_id"], 11)
        self.assertFalse(fake_fallback_events_db.dashboard_summary_calls[0]["include_requests"])
        self.assertEqual(set(response.json()["previous"]["fallback"]), {"summary"})

    def test_usage_dashboard_rejects_invalid_scope_and_filters(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db, _FakeApiKeysDB(valid_key_id=7)) as client:
            invalid_scope = client.get(
                "/v1/api/analytics-dashboard?api_key_scope=unknown",
                headers={"Authorization": "Bearer test-gateway-key"},
            )
            unattributed_with_ignored_api_key_id = client.get(
                "/v1/api/analytics-dashboard?api_key_scope=unattributed&api_key_id=7",
                headers={"Authorization": "Bearer test-gateway-key"},
            )
            invalid_bucket = client.get(
                "/v1/api/analytics-dashboard?bucket=minute",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(invalid_scope.status_code, 400)
        self.assertEqual(unattributed_with_ignored_api_key_id.status_code, 200)
        self.assertEqual(invalid_bucket.status_code, 400)
        self.assertEqual(len(fake_tokens_usage_db.dashboard_calls), 1)
        self.assertTrue(fake_tokens_usage_db.dashboard_calls[0]["api_key_unattributed"])

    def test_analytics_dashboard_propagates_native_costs_in_totals_and_previous_totals(self):
        fake_tokens_usage_db = _FakeTokensUsageDB(
            native_costs={"RUB": 150.5},
            previous_native_costs={"EUR": 2.5, "RUB": 40.0},
        )

        with self._client(fake_tokens_usage_db, _FakeApiKeysDB(valid_key_id=7)) as client:
            response = client.get(
                "/v1/api/analytics-dashboard?range=24h&compare=previous",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["totals"]["native_costs"], {"RUB": 150.5})
        self.assertEqual(payload["previous"]["totals"]["native_costs"], {"EUR": 2.5, "RUB": 40.0})

    def test_analytics_dashboard_omits_native_costs_when_absent(self):
        fake_tokens_usage_db = _FakeTokensUsageDB()

        with self._client(fake_tokens_usage_db, _FakeApiKeysDB(valid_key_id=7)) as client:
            response = client.get(
                "/v1/api/analytics-dashboard?range=24h&compare=previous",
                headers={"Authorization": "Bearer test-gateway-key"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertNotIn("native_costs", payload["totals"])
        self.assertNotIn("native_costs", payload["previous"]["totals"])


class DashboardNativeCostsAggregationTests(unittest.TestCase):
    @staticmethod
    def _record_event(
        db: TokensUsageDB,
        event_id: str,
        *,
        occurred_at: datetime,
        provider: str,
        cost: float,
        native_costs: tuple[tuple[str, float], ...] = (),
        api_key_id: int | None = 7,
    ) -> None:
        event = AccountingEvent(
            version=ACCOUNTING_EVENT_VERSION,
            event_id=event_id,
            kind=AccountingEventKind.CHARGE,
            api_key_id=api_key_id,
            method="POST",
            route_template="/v1/chat/completions",
            operation="chat",
            gateway_model="gateway/chat",
            provider=provider,
            model="model-a",
            usage=AccountingUsage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                cost=cost,
                native_costs=native_costs,
                duration_ms=100,
            ),
            cost_source=CostSource.UPSTREAM,
            occurred_at=occurred_at,
        )
        db.accept_accounting_event(event)

    def test_dashboard_usage_and_summary_omit_native_costs_for_usd_only(self):
        now = datetime(2026, 7, 13, 12, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(os.environ, {"GATEWAY_DB_DIR": tmp_dir}):
                db = TokensUsageDB(db_filename="native-usd-only.db")
                self._record_event(
                    db,
                    "evt-usd-1",
                    occurred_at=now - timedelta(hours=1),
                    provider="openrouter",
                    cost=0.15,
                )

                dashboard = asyncio.run(
                    db.get_dashboard_usage("hour", now - timedelta(hours=24), now)
                )
                summary = asyncio.run(
                    db.get_dashboard_usage_summary(now - timedelta(hours=24), now)
                )

        self.assertNotIn("native_costs", dashboard["summary"])
        self.assertNotIn("native_costs", summary)
        self.assertAlmostEqual(dashboard["summary"]["cost"], 0.15)
        self.assertAlmostEqual(summary["cost"], 0.15)

    def test_dashboard_usage_and_summary_aggregate_mixed_usd_and_rub(self):
        now = datetime(2026, 7, 13, 12, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(os.environ, {"GATEWAY_DB_DIR": tmp_dir}):
                db = TokensUsageDB(db_filename="native-mixed.db")
                self._record_event(
                    db,
                    "evt-usd",
                    occurred_at=now - timedelta(hours=3),
                    provider="openrouter",
                    cost=0.2,
                )
                self._record_event(
                    db,
                    "evt-rub-1",
                    occurred_at=now - timedelta(hours=2),
                    provider="polza",
                    cost=0.5,
                    native_costs=(("RUB", 50.0),),
                )
                self._record_event(
                    db,
                    "evt-rub-2",
                    occurred_at=now - timedelta(hours=1),
                    provider="polza",
                    cost=0.25,
                    native_costs=(("RUB", 25.5),),
                )

                dashboard = asyncio.run(
                    db.get_dashboard_usage("hour", now - timedelta(hours=24), now)
                )
                summary = asyncio.run(
                    db.get_dashboard_usage_summary(now - timedelta(hours=24), now)
                )

        self.assertAlmostEqual(dashboard["summary"]["cost"], 0.95)
        self.assertAlmostEqual(summary["cost"], 0.95)
        self.assertEqual(dashboard["summary"]["native_costs"], {"RUB": 75.5})
        self.assertEqual(summary["native_costs"], {"RUB": 75.5})

    def test_dashboard_usage_and_summary_aggregate_multiple_currencies_with_filters_and_skip_malformed(self):
        now = datetime(2026, 7, 13, 12, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(os.environ, {"GATEWAY_DB_DIR": tmp_dir}):
                db = TokensUsageDB(db_filename="native-multi-filter.db")
                self._record_event(
                    db,
                    "evt-rub-k7",
                    occurred_at=now - timedelta(hours=2),
                    provider="polza",
                    cost=0.5,
                    native_costs=(("RUB", 50.0),),
                    api_key_id=7,
                )
                self._record_event(
                    db,
                    "evt-eur-k7",
                    occurred_at=now - timedelta(hours=1),
                    provider="eu-provider",
                    cost=1.1,
                    native_costs=(("EUR", 1.0),),
                    api_key_id=7,
                )
                self._record_event(
                    db,
                    "evt-rub-k9",
                    occurred_at=now - timedelta(hours=1),
                    provider="polza",
                    cost=0.3,
                    native_costs=(("RUB", 30.0),),
                    api_key_id=9,
                )
                self._record_event(
                    db,
                    "evt-old-rub",
                    occurred_at=now - timedelta(days=5),
                    provider="polza",
                    cost=0.9,
                    native_costs=(("RUB", 90.0),),
                    api_key_id=7,
                )
                malformed_native_costs = (
                    "{broken-json",
                    '[["RUB", true]]',
                    '[["RUB", NaN]]',
                    '[["RUB", Infinity]]',
                    f'[["RUB", {10**400}]]',
                    '[["RUB", -50.0]]',
                    '[["", 10.0]]',
                    '[["   ", 10.0]]',
                    '{"RUB": 10.0}',
                )
                with sqlite3.connect(db.db_path) as conn:
                    for offset, raw_native_costs in enumerate(malformed_native_costs, start=1):
                        conn.execute(
                            """
                            INSERT INTO tokens_usage (
                                timestamp, total_tokens, cost, provider, api_key_id, native_costs
                            ) VALUES (?, 1, 0.0, 'polza', 7, ?)
                            """,
                            ((now - timedelta(minutes=offset)).isoformat(), raw_native_costs),
                        )

                window_start = now - timedelta(hours=24)
                all_dashboard = asyncio.run(
                    db.get_dashboard_usage("hour", window_start, now, api_key_id=7)
                )
                all_summary = asyncio.run(
                    db.get_dashboard_usage_summary(window_start, now, api_key_id=7)
                )
                polza_summary = asyncio.run(
                    db.get_dashboard_usage_summary(
                        window_start, now, api_key_id=7, provider="polza"
                    )
                )
                usd_only_summary = asyncio.run(
                    db.get_dashboard_usage_summary(
                        window_start, now, provider="non-existent"
                    )
                )

        self.assertEqual(list(all_dashboard["summary"]["native_costs"]), ["EUR", "RUB"])
        self.assertEqual(all_dashboard["summary"]["native_costs"], {"EUR": 1.0, "RUB": 50.0})
        self.assertEqual(all_summary["native_costs"], {"EUR": 1.0, "RUB": 50.0})
        self.assertEqual(polza_summary["native_costs"], {"RUB": 50.0})
        self.assertNotIn("native_costs", usd_only_summary)


if __name__ == "__main__":
    unittest.main()
