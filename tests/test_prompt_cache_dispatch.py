import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

import main
from tests.chat_accounting_test_support import install_main_chat_accounting_double

EPHEMERAL = {"type": "ephemeral"}
# Comfortably above the 1024-token threshold for any tokenizer.
LONG_TEXT = " ".join(f"word{i}" for i in range(3000))


def _completion(response_id: str) -> dict:
    return {
        "id": response_id,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    }


class PromptCacheDispatchTests(unittest.TestCase):
    def setUp(self):
        self._accounting_stack = ExitStack()
        self.addCleanup(self._accounting_stack.close)
        install_main_chat_accounting_double(self._accounting_stack)
        config_update_coordinator = Mock()
        config_update_coordinator.close = AsyncMock()
        patchers = (
            patch.object(main.AtomicConfigFileTransaction, "recover_pending"),
            patch(
                "llm_gateway_core.services.runtime_candidate.build_operation_cost_calculator_registry",
                return_value={},
            ),
            patch("main.ConfigUpdateCoordinator", return_value=config_update_coordinator),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _config_loader(self, providers: dict, chain: list[tuple[str, str]]) -> Mock:
        fake_config_loader = Mock()
        fake_config_loader.providers_config = providers
        fake_config_loader.fallback_rules = {
            "gateway-model": {
                "fallback_models": [
                    {"provider": provider, "model": model, "use_provider_order_as_fallback": False}
                    for provider, model in chain
                ],
                "rotate_models": False,
            }
        }
        fake_config_loader.load_providers.return_value = fake_config_loader.providers_config
        fake_config_loader.load_fallback_rules.return_value = fake_config_loader.fallback_rules
        fake_config_loader.load_complete.return_value = fake_config_loader
        return fake_config_loader

    def _post(self, config_loader_cls, async_client_ctor, loader, path: str, body: dict):
        config_loader_cls.return_value = loader
        fake_http_client = Mock()
        fake_http_client.aclose = AsyncMock()
        async_client_ctor.return_value = fake_http_client
        with patch.object(main.settings, "gateway_api_key", "test-gateway-key"):
            with TestClient(main.app) as client:
                return client.post(path, json=body, headers={"Authorization": "Bearer test-gateway-key"})

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_auto_markers_reach_anthropic_provider_and_do_not_leak_to_next_attempt(
        self, config_loader_cls, async_client_ctor, _tokens_usage_db, make_llm_request_mock
    ):
        loader = self._config_loader(
            {
                "claude": SimpleNamespace(
                    baseUrl="https://api.anthropic.example", apikey="K", type="anthropic", prompt_cache="auto"
                ),
                "plain": SimpleNamespace(baseUrl="https://plain.example", apikey="K"),
            },
            [("claude", "claude-x"), ("plain", "plain-model")],
        )
        make_llm_request_mock.side_effect = [
            (None, "upstream failed"),
            (_completion("second"), None),
        ]
        body = {
            "model": "gateway-model",
            "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": LONG_TEXT}],
        }

        response = self._post(config_loader_cls, async_client_ctor, loader, "/v1/chat/completions", body)

        self.assertEqual(response.status_code, 200, response.text)
        anthropic_payload = make_llm_request_mock.await_args_list[0].args[3]
        self.assertEqual(
            anthropic_payload["system"], [{"type": "text", "text": "be brief", "cache_control": EPHEMERAL}]
        )
        self.assertEqual(anthropic_payload["messages"][-1]["content"][-1]["cache_control"], EPHEMERAL)
        plain_payload = make_llm_request_mock.await_args_list[1].args[3]
        self.assertEqual(plain_payload["messages"], body["messages"])

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_openrouter_claude_gets_markers_only_when_auto(
        self, config_loader_cls, async_client_ctor, _tokens_usage_db, make_llm_request_mock
    ):
        loader = self._config_loader(
            {
                "orouter": SimpleNamespace(
                    baseUrl="https://openrouter.ai/api/v1",
                    apikey="K",
                    prompt_cache="auto",
                    models={"anthropic/claude-off": {"prompt_cache": "off"}},
                ),
            },
            [("orouter", "anthropic/claude-off"), ("orouter", "anthropic/claude-on")],
        )
        make_llm_request_mock.side_effect = [(None, "upstream failed"), (_completion("second"), None)]
        body = {"model": "gateway-model", "messages": [{"role": "user", "content": LONG_TEXT}]}

        response = self._post(config_loader_cls, async_client_ctor, loader, "/v1/chat/completions", body)

        self.assertEqual(response.status_code, 200, response.text)
        off_payload = make_llm_request_mock.await_args_list[0].args[3]
        self.assertEqual(off_payload["messages"][-1]["content"], LONG_TEXT)
        on_payload = make_llm_request_mock.await_args_list[1].args[3]
        self.assertEqual(
            on_payload["messages"][-1]["content"],
            [{"type": "text", "text": LONG_TEXT, "cache_control": EPHEMERAL}],
        )

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_anthropic_client_markers_reach_only_auto_targets(
        self, config_loader_cls, async_client_ctor, _tokens_usage_db, make_llm_request_mock
    ):
        loader = self._config_loader(
            {
                "plain": SimpleNamespace(baseUrl="https://plain.example", apikey="K"),
                "orouter": SimpleNamespace(
                    baseUrl="https://openrouter.ai/api/v1",
                    apikey="K",
                    prompt_cache="auto",
                    models={"anthropic/claude-off": {"prompt_cache": "off"}},
                ),
            },
            [("plain", "plain-model"), ("orouter", "anthropic/claude-off"), ("orouter", "anthropic/claude-on")],
        )
        make_llm_request_mock.side_effect = [
            (None, "upstream failed"),
            (None, "upstream failed"),
            (_completion("third"), None),
        ]
        body = {
            "model": "gateway-model",
            "max_tokens": 100,
            "system": [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": LONG_TEXT}]}],
        }

        response = self._post(config_loader_cls, async_client_ctor, loader, "/v1/messages", body)

        self.assertEqual(response.status_code, 200, response.text)
        payloads = [call.args[3] for call in make_llm_request_mock.await_args_list]
        # Targets without prompt_cache=auto get the plain shape sent before F3.
        for payload in payloads[:2]:
            self.assertEqual(
                payload["messages"],
                [{"role": "system", "content": "sys"}, {"role": "user", "content": LONG_TEXT}],
            )
        # Client marker passes through; no automatic markers are added on top.
        self.assertEqual(
            payloads[2]["messages"][0]["content"],
            [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}],
        )
        self.assertEqual(payloads[2]["messages"][-1]["content"], LONG_TEXT)

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_marked_messages_for_auto_target_are_compressed_too(
        self, config_loader_cls, async_client_ctor, _tokens_usage_db, make_llm_request_mock
    ):
        loader = self._config_loader(
            {"orouter": SimpleNamespace(baseUrl="https://openrouter.ai/api/v1", apikey="K", prompt_cache="auto")},
            [("orouter", "anthropic/claude-on")],
        )
        loader.fallback_rules["gateway-model"]["compress_tool_results"] = True
        make_llm_request_mock.side_effect = [(_completion("first"), None)]
        tool_output = "data line\n" * 600
        body = {
            "model": "gateway-model",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": "run it"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "a", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": tool_output, "cache_control": EPHEMERAL}]},
            ],
        }

        response = self._post(config_loader_cls, async_client_ctor, loader, "/v1/messages", body)

        self.assertEqual(response.status_code, 200, response.text)
        tool_content = make_llm_request_mock.await_args_list[0].args[3]["messages"][-1]["content"]
        self.assertEqual(tool_content[-1]["cache_control"], EPHEMERAL)
        self.assertLess(len(tool_content[-1]["text"]), len(tool_output))

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_openai_client_markers_reach_anthropic_provider_only_with_auto(
        self, config_loader_cls, async_client_ctor, _tokens_usage_db, make_llm_request_mock
    ):
        loader = self._config_loader(
            {
                "claude-plain": SimpleNamespace(baseUrl="https://a.example", apikey="K", type="anthropic"),
                "claude-auto": SimpleNamespace(
                    baseUrl="https://b.example", apikey="K", type="anthropic", prompt_cache="auto"
                ),
            },
            [("claude-plain", "claude-x"), ("claude-auto", "claude-x")],
        )
        anthropic_message = {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        make_llm_request_mock.side_effect = [(None, "upstream failed"), (anthropic_message, None)]
        body = {
            "model": "gateway-model",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}]},
                {"role": "user", "content": LONG_TEXT},
            ],
        }

        response = self._post(config_loader_cls, async_client_ctor, loader, "/v1/chat/completions", body)

        self.assertEqual(response.status_code, 200, response.text)
        plain_payload = make_llm_request_mock.await_args_list[0].args[3]
        self.assertEqual(plain_payload["system"], "sys")
        self.assertEqual(plain_payload["messages"], [{"role": "user", "content": [{"type": "text", "text": LONG_TEXT}]}])
        auto_payload = make_llm_request_mock.await_args_list[1].args[3]
        self.assertEqual(auto_payload["system"], [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}])
        self.assertNotIn("cache_control", auto_payload["messages"][-1]["content"][-1])

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_openai_client_assistant_marker_disables_auto_markers(
        self, config_loader_cls, async_client_ctor, _tokens_usage_db, make_llm_request_mock
    ):
        loader = self._config_loader(
            {"claude-auto": SimpleNamespace(
                baseUrl="https://b.example", apikey="K", type="anthropic", prompt_cache="auto")},
            [("claude-auto", "claude-x")],
        )
        make_llm_request_mock.side_effect = [({
            "id": "msg", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1},
        }, None)]
        body = {
            "model": "gateway-model",
            "messages": [
                {"role": "user", "content": LONG_TEXT},
                {"role": "assistant", "content": [{"type": "text", "text": "a", "cache_control": EPHEMERAL}]},
                {"role": "user", "content": "next"},
            ],
        }

        response = self._post(config_loader_cls, async_client_ctor, loader, "/v1/chat/completions", body)

        self.assertEqual(response.status_code, 200, response.text)
        payload = make_llm_request_mock.await_args_list[0].args[3]
        self.assertNotIn("cache_control", str(payload))

    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_count_tokens_ignores_client_markers(self, config_loader_cls, async_client_ctor, _tokens_usage_db):
        loader = self._config_loader({"plain": SimpleNamespace(baseUrl="https://plain.example", apikey="K")},
                                     [("plain", "plain-model")])
        plain = {
            "model": "gateway-model",
            "system": [{"type": "text", "text": "You are Claude Code."}, {"type": "text", "text": "Big system."}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": "do"}]}],
        }
        marked = {
            **plain,
            "system": [plain["system"][0], {**plain["system"][1], "cache_control": EPHEMERAL}],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hi"}, {"type": "text", "text": "do", "cache_control": EPHEMERAL}]}],
        }
        path = "/v1/messages/count_tokens"

        plain_count = self._post(config_loader_cls, async_client_ctor, loader, path, plain).json()
        marked_count = self._post(config_loader_cls, async_client_ctor, loader, path, marked).json()

        self.assertEqual(marked_count, plain_count)

    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_fusion_gets_unmarked_body_from_anthropic_client(
        self, config_loader_cls, async_client_ctor, _tokens_usage_db
    ):
        loader = self._config_loader({"plain": SimpleNamespace(baseUrl="https://plain.example", apikey="K")},
                                     [("plain", "plain-model")])
        loader.fusion_rules = {
            "gateway-model": {
                "panel": [{"provider": "plain", "model": "m1"}],
                "main_model": {"provider": "plain", "model": "main"},
            }
        }
        captured = {}

        async def _fake_run(**kwargs):
            captured.update(kwargs)
            return _completion("fusion")

        body = {
            "model": "gateway-model",
            "max_tokens": 100,
            "system": [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]}],
        }
        with patch(
            "llm_gateway_core.services.fusion_ensemble.FusionEnsembleService.run",
            side_effect=_fake_run,
            autospec=False,
        ), patch(
            "llm_gateway_core.services.fusion_ensemble.FusionEnsembleService.run_observed",
            side_effect=_fake_run,
            autospec=False,
        ):
            self._post(config_loader_cls, async_client_ctor, loader, "/v1/messages", body)

        self.assertEqual(
            captured["request_body"]["messages"],
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        )


if __name__ == "__main__":
    unittest.main()
