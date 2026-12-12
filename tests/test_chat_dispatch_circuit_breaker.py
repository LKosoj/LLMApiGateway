"""Provider circuit breaker across a chat fallback chain (full app, upstream mocked)."""
from __future__ import annotations

import math
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

import main
from llm_gateway_core.config.schemas import CircuitBreakerConfig
from llm_gateway_core.config.validation import _ConfigValidationMixin
from llm_gateway_core.services.request_handler import RequestErrorDetail
from llm_gateway_core.services.upstream_routing_state import CircuitBreakerSettings, fingerprint_api_key
from tests.chat_accounting_test_support import install_main_chat_accounting_double

BREAKER = CircuitBreakerConfig(failure_threshold=2, window_seconds=60, open_seconds=30)
SETTINGS = CircuitBreakerSettings.from_config(BREAKER)


def _completion(response_id: str) -> dict:
    return {
        "id": response_id,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    }


def _config_loader(rules: list[dict], *, breaker_providers: set[str], extra_rule: dict | None = None,
                   fallback_rules: dict | None = None) -> Mock:
    config_loader = Mock()
    config_loader.configured_paths = {}
    config_loader.operation_rules = {}
    providers: dict[str, Any] = {}
    for provider in {rule["provider"] for rule in rules} | {"direct-provider"}:
        attrs: dict[str, Any] = {"baseUrl": f"https://{provider}.example", "apikey": f"KEY-{provider}"}
        if provider in breaker_providers:
            attrs["circuit_breaker"] = BREAKER
        providers[provider] = SimpleNamespace(**attrs)
    config_loader.providers_config = providers
    config_loader.fallback_rules = fallback_rules or {
        "gateway-model": {
            "fallback_models": rules,
            "rotate_models": False,
            **(extra_rule or {}),
        }
    }
    config_loader.model_rules = {}
    config_loader.fusion_rules = {}
    config_loader.router_rules = {}
    config_loader.load_providers.return_value = providers
    config_loader.load_fallback_rules.return_value = config_loader.fallback_rules
    config_loader.load_operation_rules.return_value = {}
    config_loader.load_complete.return_value = config_loader
    return config_loader


def _rule(provider: str) -> dict:
    return {"provider": provider, "model": f"{provider}-model", "use_provider_order_as_fallback": False}


class ChatDispatchCircuitBreakerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._stack = ExitStack()
        self.addCleanup(self._stack.close)
        install_main_chat_accounting_double(self._stack)
        coordinator = Mock()
        coordinator.close = AsyncMock()
        patcher = patch("main.ConfigUpdateCoordinator", return_value=coordinator)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _post(self, config_loader: Mock, make_request_mock: Mock, *, open_providers: tuple[str, ...] = (),
              model: str = "gateway-model", headers: dict | None = None,
              prepare=None) -> Any:
        fake_http_client = Mock()
        fake_http_client.aclose = AsyncMock()
        with patch("main.ConfigLoader", return_value=config_loader), \
                patch("main.TokensUsageDB"), \
                patch("main.create_shared_http_client", return_value=fake_http_client), \
                patch.object(main.settings, "gateway_api_key", "test-gateway-key"):
            with TestClient(main.app) as client:
                state = main.app.state.services.upstream_routing_state
                for provider in open_providers:
                    for _ in range(SETTINGS.failure_threshold):
                        state.circuit_record(provider, SETTINGS, failed=True, probe=False, error_detail="seed")
                if prepare is not None:
                    prepare(state)
                response = client.post(
                    "/v1/chat/completions",
                    json={"model": model, "messages": [{"role": "user", "content": "hello"}]},
                    headers={"Authorization": "Bearer test-gateway-key", **(headers or {})},
                )
                self.state_after = state
                return response

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    def test_chain_moves_to_next_model_when_first_provider_is_open(self, make_request: Mock) -> None:
        make_request.return_value = (_completion("from-b"), None)
        loader = _config_loader([_rule("prov-a"), _rule("prov-b")], breaker_providers={"prov-a"})
        response = self._post(loader, make_request, open_providers=("prov-a",))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(make_request.await_count, 1)
        self.assertEqual(make_request.await_args.args[1], "https://prov-b.example/chat/completions")

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    def test_all_open_returns_503_with_retry_after_and_reason(self, make_request: Mock) -> None:
        loader = _config_loader([_rule("prov-a"), _rule("prov-b")], breaker_providers={"prov-a", "prov-b"})
        response = self._post(loader, make_request, open_providers=("prov-a", "prov-b"))
        self.assertEqual(response.status_code, 503)
        make_request.assert_not_called()
        body = response.json()
        self.assertIn("provider circuit breaker is open", body["detail"])
        self.assertEqual([a["error_class"] for a in body["attempts"]], ["circuit_open", "circuit_open"])
        self.assertEqual(response.headers["Retry-After"], "30")
        self.assertEqual(body["retry_after_seconds"], 30)

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    def test_retry_after_takes_min_of_cooldown_and_breaker(self, make_request: Mock) -> None:
        make_request.return_value = (None, RequestErrorDetail("Rate limit exceeded, please slow down", status_code=429))
        loader = _config_loader([_rule("prov-a"), _rule("prov-b")], breaker_providers={"prov-a"})
        response = self._post(loader, make_request, open_providers=("prov-a",))
        self.assertEqual(response.status_code, 503)
        # 429 transient cooldown is 90s, the breaker has 30s left: the smaller one wins.
        self.assertEqual(response.headers["Retry-After"], "30")

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    def test_circuit_skip_does_not_overwrite_real_last_error(self, make_request: Mock) -> None:
        make_request.return_value = (None, RequestErrorDetail("real upstream explosion", status_code=400))
        loader = _config_loader([_rule("prov-a"), _rule("prov-b")], breaker_providers={"prov-b"})
        response = self._post(loader, make_request, open_providers=("prov-b",))
        self.assertEqual(response.status_code, 503)
        self.assertIn("real upstream explosion", response.json()["detail"])
        self.assertNotIn("circuit breaker", response.json()["detail"])

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    def test_skip_does_not_burn_max_total_attempts(self, make_request: Mock) -> None:
        make_request.return_value = (_completion("from-b"), None)
        loader = _config_loader(
            [_rule("prov-a"), _rule("prov-b")], breaker_providers={"prov-a"}, extra_rule={"max_total_attempts": 1}
        )
        response = self._post(loader, make_request, open_providers=("prov-a",))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(make_request.await_args.args[1], "https://prov-b.example/chat/completions")

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    def test_direct_provider_header_ignores_open_breaker(self, make_request: Mock) -> None:
        make_request.return_value = (_completion("direct"), None)
        loader = _config_loader([_rule("prov-a")], breaker_providers={"prov-a", "direct-provider"})
        response = self._post(
            loader,
            make_request,
            open_providers=("direct-provider",),
            headers={"X-LLMGateway-Provider": "direct-provider"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(make_request.await_args.args[1], "https://direct-provider.example/chat/completions")
        snapshot = self.state_after.circuit_breaker_snapshot("direct-provider", SETTINGS)
        self.assertEqual(snapshot["state"], "open")
        self.assertEqual(snapshot["opened_count"], 1)

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    def test_upstream_model_pool_goes_through_breaker(self, make_request: Mock) -> None:
        make_request.return_value = (_completion("from-b"), None)
        pool_rules = _ConfigValidationMixin()._model_pool_fallback_rules(
            {"upstream_model_pools": {"pool-model": {"fallback_models": [_rule("prov-a"), _rule("prov-b")]}}},
            {},
        )
        loader = _config_loader([_rule("prov-a"), _rule("prov-b")], breaker_providers={"prov-a"},
                                fallback_rules=pool_rules)
        response = self._post(loader, make_request, open_providers=("prov-a",), model="pool-model")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(make_request.await_count, 1)
        self.assertEqual(make_request.await_args.args[1], "https://prov-b.example/chat/completions")

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    def test_breaker_opens_from_real_upstream_failures_in_a_chain(self, make_request: Mock) -> None:
        make_request.return_value = (None, RequestErrorDetail("bad gateway", status_code=502))
        loader = _config_loader([_rule("prov-a")], breaker_providers={"prov-a"},
                                extra_rule={})
        loader.fallback_rules["gateway-model"]["fallback_models"][0]["retry_count"] = 3
        response = self._post(loader, make_request)
        self.assertEqual(response.status_code, 503)
        # Two counted failures open the breaker; the remaining retries are skipped.
        self.assertEqual(make_request.await_count, 2)
        self.assertEqual(self.state_after.circuit_breaker_snapshot("prov-a", SETTINGS)["state"], "open")
        # The client sees the real upstream error, not the skip reason.
        detail = str(response.json())
        self.assertIn("bad gateway", detail)
        self.assertNotIn("circuit breaker is open", detail)
        # The only key cools down longer than the breaker stays open, so the
        # provider is not usable before the key cooldown ends: no early 30 s.
        cooldown = self.state_after.cooldown_remaining_seconds("prov-a", "prov-a-model", fingerprint_api_key("KEY-prov-a"))
        self.assertGreater(cooldown, SETTINGS.open_seconds)
        self.assertEqual(response.headers.get("Retry-After"), str(math.ceil(cooldown)))


if __name__ == "__main__":
    unittest.main()
