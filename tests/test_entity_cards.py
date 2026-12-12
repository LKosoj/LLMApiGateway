"""Тесты карточек провайдера и gateway-модели (/v1/admin/.../card) и действий над ними."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_gateway_core.api.auth_ui import auth_router
from llm_gateway_core.api.v1.entity_cards import router as cards_router
from llm_gateway_core.config.loader import ConfigLoader
from llm_gateway_core.config.schemas import ProviderDetails
from llm_gateway_core.middleware.auth import (
    ROLE_USER,
    SESSION_COOKIE_NAME,
    ApiKeyAuthMiddleware,
    create_authenticated_session,
)
from llm_gateway_core.middleware.runtime_snapshot import RuntimeSnapshotMiddleware
from llm_gateway_core.services.upstream_latency_stats import UpstreamLatencyStats
from llm_gateway_core.services.upstream_routing_state import (
    CircuitBreakerSettings,
    UpstreamRoutingState,
    fingerprint_api_key,
)
from llm_gateway_core.utils.usage_tracking import ModelCostRates
from tests.runtime_test_support import installed_runtime

MASTER_KEY = "test-cards-master"
SECRET = "sk-super-secret-value"
POOL_SECRET = "sk-pool-secret-value"
SECRET_FP = fingerprint_api_key(SECRET)
POOL_FP = fingerprint_api_key(POOL_SECRET)
BREAKER = CircuitBreakerSettings(failure_threshold=2, window_seconds=60.0, open_seconds=30.0)


def _provider(*, breaker: bool, pool: bool = False) -> ProviderDetails:
    data: dict = {
        "baseUrl": "https://user:pass@api.example.com/v1?token=abc",
        "apikey": SECRET,
        "custom_headers": {"X-Private": "header-secret"},
        "models": {"m1": {"upstream_limits": {"rpm": 10}}, "m2": {}, "m3": {}},
    }
    if breaker:
        data["circuit_breaker"] = {"failure_threshold": 2, "window_seconds": 60, "open_seconds": 30}
    if pool:
        data["upstream_key_pools"] = {"extra": {"keys": [{"id": "k2", "apikey": POOL_SECRET}]}}
    return ProviderDetails.model_validate(data)


def _chain(strategy: str | None = None, **extra) -> dict:
    rule = {
        "fallback_models": [
            {"provider": "alpha", "model": "m1"},
            {"provider": "beta", "model": "m2"},
            {"provider": "alpha", "model": "m3"},
        ],
        **extra,
    }
    if strategy:
        rule["strategy"] = strategy
    return rule


def _loader(rules: dict | None = None) -> ConfigLoader:
    loader = ConfigLoader()
    loader.providers_config = {
        "alpha": _provider(breaker=True, pool=True),
        "beta": _provider(breaker=False),
    }
    loader.fallback_rules = rules if rules is not None else {"gw": _chain()}
    loader.operation_rules = {"image": {"img-op": {"routes": [{"provider": "beta", "model": "m2"}]}}}
    loader.fusion_rules = {}
    loader.model_rules = {}
    loader.router_rules = {}
    loader._fallback_rules_base = {}
    return loader


def _db_doubles() -> dict:
    usage = AsyncMock()
    usage.get_dashboard_usage_summary.return_value = {"requests": 5, "cost": 0.5, "avg_duration_ms": 100}
    events = AsyncMock()
    events.get_dashboard_fallback.return_value = {
        "summary": {"attempts": 7, "errors": 2},
        "requests": {"total": 5},
        "series": [],
        "error_types": [{"error_type": "timeout", "count": 2}],
        "upstream": [{"provider": "alpha", "model": "m1", "attempts": 7}],
    }
    return {"tokens_usage_db": usage, "fallback_events_db": events}


def _app(
    loader: ConfigLoader,
    state: UpstreamRoutingState,
    stats: UpstreamLatencyStats,
    prices=None,
    **service_overrides,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with installed_runtime(
            app,
            config_loader=loader,
            snapshot_overrides={"cost_rate_registry": prices or {}},
            upstream_routing_state=state,
            upstream_latency_stats=stats,
            **_db_doubles(),
            **service_overrides,
        ):
            yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(auth_router)
    app.include_router(cards_router, prefix="/v1")
    app.add_middleware(RuntimeSnapshotMiddleware)
    app.add_middleware(ApiKeyAuthMiddleware)
    return app


class _ExploringRng:
    """Генератор, при любом вызове толкающий выбор в exploration; считает обращения."""

    def __init__(self) -> None:
        self.calls = 0

    def random(self) -> float:
        self.calls += 1
        return 0.0

    def sample(self, population, k):
        self.calls += 1
        return list(population)[:k]

    def randrange(self, size):
        self.calls += 1
        return 0


class _FakeApiKeysDB:
    """Виртуальный ключ с id=11, как в tests/test_stats_api.py."""

    def get_by_id(self, key_id: int):
        if key_id != 11:
            return None
        return SimpleNamespace(
            id=11, name="user-key", disabled=False, budget_usd=None, spent_usd=0.0,
            budget_period="none", last_used_at=None,
        )

    def list_all(self):
        return [self.get_by_id(11)]


class EntityCardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.patchers = [
            patch("llm_gateway_core.middleware.auth.settings.gateway_api_key", MASTER_KEY),
            patch("llm_gateway_core.api.auth_ui.settings.gateway_api_key", MASTER_KEY),
        ]
        for p in self.patchers:
            p.start()
        self.state = UpstreamRoutingState()
        self.stats = UpstreamLatencyStats()
        self.headers = {"Authorization": f"Bearer {MASTER_KEY}"}

    def tearDown(self) -> None:
        for p in self.patchers:
            p.stop()

    def _client(self, rules: dict | None = None, prices=None) -> TestClient:
        return TestClient(_app(_loader(rules), self.state, self.stats, prices))

    def _model_card(self, client: TestClient, name: str = "gw") -> dict:
        resp = client.get(f"/v1/admin/models/{name}/card", headers=self.headers)
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def _break_circuit(self) -> None:
        for _ in range(2):
            self.state.circuit_record("alpha", BREAKER, failed=True, probe=False, error_detail="boom")

    def _cool(self, provider: str, model: str) -> None:
        self.state.record_failure(
            provider, model, SECRET_FP, "boom", temporary=True, apply_penalty=False, retry_after=120.0
        )

    def _feed_latency(self, provider: str, model: str, ttft: float, ok: bool = True, n: int = 4) -> None:
        for _ in range(n):
            self.stats.record_ttft(provider, model, ttft)
            self.stats.record_ms_per_token(provider, model, ttft * 100, 100)
            self.stats.record_outcome(provider, model, ok)

    # ── provider card ─────────────────────────────────────────────────────────

    def test_provider_card_has_no_secrets(self):
        self._break_circuit()
        with self._client() as client:
            resp = client.get("/v1/admin/providers/alpha/card", headers=self.headers)
        self.assertEqual(resp.status_code, 200, resp.text)
        for secret in (SECRET, POOL_SECRET, "header-secret", "user:pass", "token=abc"):
            self.assertNotIn(secret, resp.text)
        card = resp.json()
        fingerprints = {key["fingerprint"] for key in card["keys"]}
        self.assertEqual(fingerprints, {SECRET_FP, POOL_FP})
        self.assertEqual(card["config"]["base_url"], "https://api.example.com/v1")
        self.assertEqual(card["config"]["custom_header_names"], ["X-Private"])

    def test_safe_base_url_keeps_ipv6_brackets(self):
        from llm_gateway_core.api.v1.entity_cards import _safe_base_url

        self.assertEqual(_safe_base_url("http://u:p@[::1]:8080/v1?x=1"), "http://[::1]:8080/v1")
        self.assertEqual(_safe_base_url("https://api.example.com/v1"), "https://api.example.com/v1")

    def test_provider_card_redacts_key_echo_in_errors(self):
        leaked = "sk-leaked-prefix-1234"
        self.state.record_failure(
            "alpha", "m1", SECRET_FP, f"bad key {leaked}", temporary=True, apply_penalty=False, retry_after=5.0
        )
        for _ in range(2):
            self.state.circuit_record("alpha", BREAKER, failed=True, probe=False, error_detail=f"Bearer {leaked}")
        with self._client() as client:
            provider_card = client.get("/v1/admin/providers/alpha/card", headers=self.headers)
            model_card = client.get("/v1/admin/models/gw/card", headers=self.headers)
        self.assertNotIn(leaked, provider_card.text)
        self.assertNotIn(leaked, model_card.text)
        self.assertIn("[redacted", provider_card.text)

    def test_provider_card_models_limits_and_latency(self):
        self._feed_latency("alpha", "m1", 200.0)
        with self._client() as client:
            card = client.get("/v1/admin/providers/alpha/card", headers=self.headers).json()
        models = {item["model"]: item for item in card["models"]}
        self.assertEqual(models["m1"]["configured_limits"], {"rpm": 10})
        self.assertTrue(models["m1"]["latency"]["ttft_ready"])
        self.assertEqual(models["m1"]["used_in"][0]["gateway_model"], "gw")
        self.assertEqual(card["period"]["attempts"], {"attempts": 7, "errors": 2})

    def test_provider_card_circuit_only_when_configured(self):
        with self._client() as client:
            with_breaker = client.get("/v1/admin/providers/alpha/card", headers=self.headers).json()
            without = client.get("/v1/admin/providers/beta/card", headers=self.headers).json()
        self.assertEqual(with_breaker["circuit_breaker"]["state"], "closed")
        self.assertIsNone(without["circuit_breaker"])

    def test_provider_card_where_used(self):
        with self._client() as client:
            card = client.get("/v1/admin/providers/beta/card", headers=self.headers).json()
        kinds = {(item["kind"], item["gateway_model"], item["position"]) for item in card["used_in"]}
        self.assertEqual(kinds, {("fallback", "gw", 2), ("operation", "img-op", 1)})

    def test_provider_card_unknown_is_404(self):
        with self._client() as client:
            resp = client.get("/v1/admin/providers/nope/card", headers=self.headers)
        self.assertEqual(resp.status_code, 404)

    def test_cards_forbidden_for_non_master(self):
        with self._client() as client:
            anonymous = client.get("/v1/admin/providers/alpha/card")
            wrong = client.get("/v1/admin/models/gw/card", headers={"Authorization": "Bearer not-master"})
            action = client.post("/v1/admin/providers/alpha/circuit/reset", headers={"Authorization": "Bearer not-master"})
        self.assertIn(anonymous.status_code, (401, 403))
        self.assertIn(wrong.status_code, (401, 403))
        self.assertIn(action.status_code, (401, 403))

    def test_cards_and_actions_forbidden_for_user_role_virtual_key(self):
        self._break_circuit()
        self._cool("alpha", "m1")
        app = _app(_loader(), self.state, self.stats, api_keys_db=_FakeApiKeysDB())
        with TestClient(app) as client:
            client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session(role=ROLE_USER, key_id=11))
            origin = {"Origin": "http://testserver"}
            responses = [
                client.get("/v1/admin/providers/alpha/card"),
                client.get("/v1/admin/models/gw/card"),
                client.post("/v1/admin/providers/alpha/circuit/reset", headers=origin),
                client.post(
                    "/v1/admin/upstream-cooldowns/clear",
                    json={"provider": "alpha", "key_fingerprint": SECRET_FP, "model": None},
                    headers=origin,
                ),
            ]
        self.assertEqual([r.status_code for r in responses], [403, 403, 403, 403])
        # действия не выполнились
        self.assertEqual(self.state.circuit_breaker_snapshot("alpha", BREAKER)["state"], "open")
        self.assertTrue(self.state.cooldown_remaining_seconds("alpha", "m1", SECRET_FP))

    # ── model card ────────────────────────────────────────────────────────────

    def test_model_card_targets_and_unavailable_reasons(self):
        self._break_circuit()
        with self._client() as client:
            card = self._model_card(client)
        self.assertEqual(card["kind"], "fallback")
        alpha, beta, _third = card["targets"]
        self.assertFalse(alpha["available"])
        self.assertIn("circuit_open", alpha["unavailable_reasons"])
        self.assertTrue(beta["available"])
        self.assertEqual(card["route_preview"]["orders"][0]["positions"], [1, 2, 3])
        self.assertEqual(card["route_preview"]["orders"][0]["first_available"], 2)

    def test_model_card_unknown_is_404_and_slash_names_work(self):
        rules = {"vendor/gw-model": _chain()}
        with self._client(rules) as client:
            ok = client.get("/v1/admin/models/vendor/gw-model/card", headers=self.headers)
            missing = client.get("/v1/admin/models/nope/card", headers=self.headers)
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(missing.status_code, 404)

    def test_preview_ordered_keeps_config_order(self):
        with self._client() as client:
            preview = self._model_card(client)["route_preview"]
        self.assertEqual(preview["strategy"], "ordered")
        self.assertFalse(preview["random"])

    def test_preview_fastest_sorts_by_measured_speed(self):
        self._feed_latency("alpha", "m1", 500.0)
        self._feed_latency("beta", "m2", 100.0)
        self._feed_latency("alpha", "m3", 300.0)
        with self._client({"gw": _chain("fastest")}) as client:
            preview = self._model_card(client)["route_preview"]
        by_kind = {item["kind"]: item["positions"] for item in preview["orders"]}
        self.assertEqual(by_kind["streaming"], [2, 3, 1])
        self.assertEqual(by_kind["non_streaming"], [2, 3, 1])

    def test_preview_cheapest_uses_prices_and_reports_missing_price(self):
        prices = {
            ("alpha", "m1"): ModelCostRates(input_rate=3.0, output_rate=3.0),
            ("beta", "m2"): ModelCostRates(input_rate=1.0, output_rate=1.0),
            ("alpha", "m3"): ModelCostRates(input_rate=2.0, output_rate=2.0),
        }
        with self._client({"gw": _chain("cheapest")}, prices) as client:
            preview = self._model_card(client)["route_preview"]
            self.assertEqual(preview["orders"][0]["positions"], [2, 3, 1])
            self.assertEqual(preview["assumed_prompt_tokens"], 1000)
        with self._client({"gw": _chain("cheapest")}) as client:
            preview = self._model_card(client)["route_preview"]
        self.assertEqual(preview["error"]["code"], "price_missing")

    def test_preview_p2c_is_random_with_probabilities(self):
        self._feed_latency("alpha", "m1", 500.0)
        self._feed_latency("beta", "m2", 100.0)
        self._feed_latency("alpha", "m3", 300.0)
        with self._client({"gw": _chain("p2c")}) as client:
            preview = self._model_card(client)["route_preview"]
        self.assertTrue(preview["random"])
        probabilities = preview["first_probabilities"]["streaming"]
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertGreater(probabilities["2"], probabilities["3"])
        self.assertGreater(probabilities["3"], probabilities["1"])
        self.assertEqual(preview["orders"], [])

    def test_preview_least_used_prefers_idle_target(self):
        for _ in range(3):
            self.state.record_attempt_start("alpha", "m1", SECRET_FP)
        with self._client({"gw": _chain("least-used")}) as client:
            card = self._model_card(client)
        self.assertEqual(card["targets"][0]["requests_last_hour"], 3)
        self.assertNotEqual(card["route_preview"]["orders"][0]["positions"][0], 1)

    def test_preview_lkgp_depends_on_client_key(self):
        with self._client({"gw": _chain("lkgp")}) as client:
            preview = self._model_card(client)["route_preview"]
        self.assertTrue(preview["depends_on_client_key"])

    def test_preview_has_no_side_effects_for_every_strategy(self):
        prices = {
            ("alpha", "m1"): ModelCostRates(input_rate=3.0, output_rate=3.0),
            ("beta", "m2"): ModelCostRates(input_rate=1.0, output_rate=1.0),
            ("alpha", "m3"): ModelCostRates(input_rate=2.0, output_rate=2.0),
        }
        self._feed_latency("alpha", "m1", 500.0)
        self._feed_latency("beta", "m2", 100.0)
        self._feed_latency("alpha", "m3", 300.0)
        self.state.record_attempt_start("alpha", "m1", SECRET_FP)
        for strategy in (None, "fastest", "cheapest", "least-used", "p2c", "lkgp"):
            for dynamic_penalty in (False, True):
                with self.subTest(strategy=strategy, dynamic_penalty=dynamic_penalty):
                    # rng, который при любом вызове запустил бы exploration, и счётчик вызовов
                    rng = _ExploringRng()
                    self.stats._rng = rng
                    before = (
                        self.state.get_status_rows(),
                        self.state.get_manual_pauses(),
                        dict(self.state._request_windows),
                        dict(self.state._states),
                        self.stats.snapshot(),
                        repr(vars(self.stats)),
                        list(self.state._last_good_targets.items()),
                    )
                    rule = _chain(strategy, dynamic_penalty=dynamic_penalty)
                    with self._client({"gw": rule}, prices) as client:
                        self._model_card(client)
                    after = (
                        self.state.get_status_rows(),
                        self.state.get_manual_pauses(),
                        dict(self.state._request_windows),
                        dict(self.state._states),
                        self.stats.snapshot(),
                        repr(vars(self.stats)),
                        list(self.state._last_good_targets.items()),
                    )
                    self.assertEqual(after, before)
                    self.assertEqual(rng.calls, 0)

    # ── actions ───────────────────────────────────────────────────────────────

    def test_circuit_reset_closes_breaker(self):
        self._break_circuit()
        self.assertEqual(self.state.circuit_breaker_snapshot("alpha", BREAKER)["state"], "open")
        with self._client() as client:
            resp = client.post("/v1/admin/providers/alpha/circuit/reset", headers=self.headers)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(self.state.circuit_breaker_snapshot("alpha", BREAKER)["state"], "closed")

    def test_circuit_reset_404_without_breaker_or_provider(self):
        with self._client() as client:
            no_block = client.post("/v1/admin/providers/beta/circuit/reset", headers=self.headers)
            unknown = client.post("/v1/admin/providers/nope/circuit/reset", headers=self.headers)
        self.assertEqual(no_block.status_code, 404)
        self.assertEqual(unknown.status_code, 404)

    def test_cooldown_clear_lifts_wait(self):
        self._cool("alpha", "m1")
        self.assertGreater(self.state.cooldown_remaining_seconds("alpha", "m1", SECRET_FP) or 0, 0)
        body = {"provider": "alpha", "key_fingerprint": SECRET_FP, "model": None}
        with self._client() as client:
            resp = client.post("/v1/admin/upstream-cooldowns/clear", json=body, headers=self.headers)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["cleared"], 1)
        self.assertFalse(self.state.cooldown_remaining_seconds("alpha", "m1", SECRET_FP))

    def test_cooldown_clear_respects_model_and_validates(self):
        self._cool("alpha", "m1")
        self._cool("alpha", "m2")
        with self._client() as client:
            resp = client.post(
                "/v1/admin/upstream-cooldowns/clear",
                json={"provider": "alpha", "key_fingerprint": SECRET_FP, "model": "m1"},
                headers=self.headers,
            )
            unknown_key = client.post(
                "/v1/admin/upstream-cooldowns/clear",
                json={"provider": "alpha", "key_fingerprint": "0" * 16, "model": None},
                headers=self.headers,
            )
            unknown_provider = client.post(
                "/v1/admin/upstream-cooldowns/clear",
                json={"provider": "nope", "key_fingerprint": SECRET_FP, "model": None},
                headers=self.headers,
            )
            bad_body = client.post(
                "/v1/admin/upstream-cooldowns/clear", json={"provider": "alpha"}, headers=self.headers
            )
        self.assertEqual(resp.json()["cleared"], 1)
        self.assertTrue(self.state.cooldown_remaining_seconds("alpha", "m2", SECRET_FP))
        self.assertEqual(unknown_key.status_code, 404)
        self.assertEqual(unknown_provider.status_code, 404)
        self.assertEqual(bad_body.status_code, 422)


if __name__ == "__main__":
    unittest.main()
