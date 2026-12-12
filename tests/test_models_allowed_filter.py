"""Verify that /v1/models and /v1/models/{id} honour a virtual key's allowed_models."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

import main
from llm_gateway_core.config.loader import ConfigLoader
from llm_gateway_core.db import api_keys_db as api_keys_db_module
from llm_gateway_core.db.api_keys_db import ApiKeysDB
from tests.chat_accounting_test_support import install_main_chat_accounting_double


PROVIDERS_TEXT = """
[
  {
    "openrouter": {
      "baseUrl": "https://openrouter.example",
      "apikey": "DIRECT-KEY"
    }
  }
]
""".strip()

RULES_TEXT = """
[
  {
    "gateway_model_name": "gateway-model-allowed",
    "fallback_models": [
      {"provider": "openrouter", "model": "upstream-a"}
    ],
    "rotate_models": false
  },
  {
    "gateway_model_name": "gateway-model-forbidden",
    "fallback_models": [
      {"provider": "openrouter", "model": "upstream-b"}
    ],
    "rotate_models": false
  }
]
""".strip()


class _EmptyFallbackResponse:
    status_code = 200
    text = '{"data":[]}'

    def json(self):
        return {"data": []}


class ModelsAllowedFilterTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.providers_path = Path(self.temp_dir.name) / "providers.json"
        self.rules_path = Path(self.temp_dir.name) / "models_fallback_rules.json"
        self.operation_rules_path = Path(self.temp_dir.name) / "models_operation_rules.json"
        self.model_rules_path = Path(self.temp_dir.name) / "models_model_rules.json"
        self.providers_path.write_text(PROVIDERS_TEXT, encoding="utf-8")
        self.rules_path.write_text(RULES_TEXT, encoding="utf-8")
        self.operation_rules_path.write_text("{}", encoding="utf-8")
        self.model_rules_path.write_text("{}\n", encoding="utf-8")

        path_patch = patch.object(
            api_keys_db_module,
            "__file__",
            str(Path(self.temp_dir.name) / "llm_gateway_core" / "db" / "api_keys_db.py"),
        )
        path_patch.start()
        self.addCleanup(path_patch.stop)

        self.api_keys_db = ApiKeysDB(db_filename="test_allowed_filter.db")

        fallback_patch = patch.object(main.settings, "fallback_provider", "openrouter")
        fallback_patch.start()
        self.addCleanup(fallback_patch.stop)

        self.config_loader = ConfigLoader(
            providers_filename=str(self.providers_path),
            fallback_rules_filename=str(self.rules_path),
            operation_rules_filename=str(self.operation_rules_path),
            model_rules_filename=str(self.model_rules_path),
        )
        self.config_loader.load_providers()
        self.config_loader.load_fallback_rules()
        self.config_loader.load_model_rules()

    @contextmanager
    def _client(self, fake_http_client: Mock | None = None):
        fake_http_client = fake_http_client or Mock()
        if "get" not in fake_http_client.__dict__:
            fake_http_client.get = AsyncMock(return_value=_EmptyFallbackResponse())
        fake_http_client.aclose = AsyncMock()
        config_update_coordinator = Mock()
        config_update_coordinator.close = AsyncMock()

        with ExitStack() as stack:
            install_main_chat_accounting_double(stack)
            stack.enter_context(patch("main.ConfigLoader", return_value=self.config_loader))
            stack.enter_context(
                patch("main.create_shared_http_client", return_value=fake_http_client)
            )
            stack.enter_context(
                patch(
                    "main.ConfigUpdateCoordinator",
                    return_value=config_update_coordinator,
                )
            )
            stack.enter_context(patch("main.TokensUsageDB"))
            stack.enter_context(patch("main.ApiKeysDB", return_value=self.api_keys_db))
            stack.enter_context(patch.object(main.settings, "gateway_api_key", "test-master"))

            with TestClient(main.app) as client:
                yield client

    def test_virtual_key_sees_only_allowed_models(self):
        record = self.api_keys_db.create(
            name="team-restricted", allowed_models=["gateway-model-allowed"]
        )
        with self._client() as client:
            response = client.get(
                "/v1/models",
                headers={"Authorization": f"Bearer {record.api_key}"},
            )

        self.assertEqual(response.status_code, 200)
        ids = {item["id"] for item in response.json()["data"]}
        self.assertEqual(ids, {"gateway-model-allowed"})

    def test_virtual_key_without_allowed_models_sees_all(self):
        record = self.api_keys_db.create(name="team-unrestricted")
        with self._client() as client:
            response = client.get(
                "/v1/models",
                headers={"Authorization": f"Bearer {record.api_key}"},
            )

        self.assertEqual(response.status_code, 200)
        ids = {item["id"] for item in response.json()["data"]}
        self.assertIn("gateway-model-allowed", ids)
        self.assertIn("gateway-model-forbidden", ids)

    def test_master_key_sees_all_models(self):
        with self._client() as client:
            response = client.get(
                "/v1/models",
                headers={"Authorization": "Bearer test-master"},
            )

        self.assertEqual(response.status_code, 200)
        ids = {item["id"] for item in response.json()["data"]}
        self.assertIn("gateway-model-allowed", ids)
        self.assertIn("gateway-model-forbidden", ids)

    def test_playground_pages_and_catalog_allow_restricted_virtual_key(self):
        record = self.api_keys_db.create(
            name="playground-restricted", allowed_models=["gateway-model-allowed"]
        )
        with self._client() as client:
            login = client.post("/auth/login", json={"api_key": record.api_key})
            self.assertEqual(login.status_code, 200)
            for path in ("/v1/ui/playground", "/v1/ui/web-playground"):
                with self.subTest(path=path):
                    self.assertEqual(client.get(path).status_code, 200)
                    response = client.get(f"{path}/models")
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["chat"], ["gateway-model-allowed"])
                    self.assertEqual(response.json()["providers"], [])
            self.assertEqual(client.get("/v1/config/providers").status_code, 403)

    def test_playground_unrestricted_virtual_key_sees_all_gateway_models(self):
        record = self.api_keys_db.create(name="playground-unrestricted")
        with self._client() as client:
            response = client.get(
                "/v1/ui/playground/models",
                headers={"Authorization": f"Bearer {record.api_key}"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["chat"], ["gateway-model-allowed", "gateway-model-forbidden"])
        self.assertEqual(response.json()["providers"], [])

    def test_playground_master_keeps_provider_catalog(self):
        with self._client() as client:
            response = client.get(
                "/v1/ui/playground/models",
                headers={"Authorization": "Bearer test-master"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["providers"], ["openrouter"])
        self.assertEqual(len(response.json()["chat"]), 2)

    def test_catalogs_filter_aliases_for_virtual_key(self):
        self.model_rules_path.write_text(
            '{"aliases": {"gateway-alias": "gateway-model-allowed"}, '
            '"excluded_models": ["gateway-model-forbidden"]}', encoding="utf-8"
        )
        self.config_loader = ConfigLoader(
            providers_filename=str(self.providers_path), fallback_rules_filename=str(self.rules_path),
            operation_rules_filename=str(self.operation_rules_path), model_rules_filename=str(self.model_rules_path),
        )
        self.config_loader.load_complete()
        record = self.api_keys_db.create(name="alias-only", allowed_models=["gateway-alias"])
        with self._client() as client:
            headers = {"Authorization": f"Bearer {record.api_key}"}
            models = client.get("/v1/models", headers=headers).json()["data"]
            docs = client.get("/v1/ui/docs/models", headers=headers).json()
            playground = client.get("/v1/ui/playground/models", headers=headers).json()
        self.assertEqual([model["id"] for model in models], ["gateway-alias"])
        self.assertEqual(docs["groups"]["chat"], ["gateway-alias"])
        self.assertEqual(playground["chat"], ["gateway-alias"])

    def test_docs_catalog_for_video_only_key(self):
        self.operation_rules_path.write_text(
            '{"videos_generations": [{"gateway_model_name": "gateway/video", '
            '"routes": [{"provider": "openrouter", "model": "video", "target_path": "/v1/videos"}]}]}', encoding="utf-8"
        )
        self.config_loader = ConfigLoader(
            providers_filename=str(self.providers_path), fallback_rules_filename=str(self.rules_path),
            operation_rules_filename=str(self.operation_rules_path), model_rules_filename=str(self.model_rules_path),
        )
        self.config_loader.load_complete()
        record = self.api_keys_db.create(name="video-only", allowed_models=["gateway/video"])
        with self._client() as client:
            headers = {"Authorization": f"Bearer {record.api_key}"}
            models = client.get("/v1/models", headers=headers).json()["data"]
            docs = client.get("/v1/ui/docs/models", headers=headers).json()
        self.assertEqual([model["id"] for model in models], ["gateway/video"])
        self.assertEqual(docs["groups"]["videos"], ["gateway/video"])
        self.assertEqual(docs["groups"]["chat"], [])

    def test_playground_requires_authentication(self):
        with self._client() as client:
            for path in ("/v1/ui/playground", "/v1/ui/web-playground"):
                self.assertEqual(client.get(path, headers={"Accept": "text/html"}, follow_redirects=False).status_code, 303)
                self.assertEqual(client.get(f"{path}/models").status_code, 401)

    def test_get_single_model_rejects_disallowed_for_virtual_key(self):
        record = self.api_keys_db.create(
            name="team-restricted-single", allowed_models=["gateway-model-allowed"]
        )
        with self._client() as client:
            response = client.get(
                "/v1/models/gateway-model-forbidden",
                headers={"Authorization": f"Bearer {record.api_key}"},
            )

        self.assertEqual(response.status_code, 403)

    def test_get_single_model_rejects_excluded_before_fallback_provider_lookup(self):
        self.model_rules_path.write_text(
            '{"excluded_models": ["blocked/*"]}\n',
            encoding="utf-8",
        )
        self.config_loader.load_model_rules()
        fake_http_client = Mock()
        fake_http_client.get = AsyncMock(return_value=_EmptyFallbackResponse())
        fake_http_client.aclose = AsyncMock()

        with self._client(fake_http_client) as client:
            fake_http_client.get.reset_mock()
            response = client.get(
                "/v1/models/blocked/model",
                headers={"Authorization": "Bearer test-master"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertIn("excluded", response.json()["detail"])
        self.assertEqual(fake_http_client.get.await_count, 0)

    def test_anthropic_count_tokens_rejects_disallowed_model_for_virtual_key(self):
        record = self.api_keys_db.create(
            name="team-restricted-count", allowed_models=["gateway-model-allowed"]
        )
        with self._client() as client:
            response = client.post(
                "/v1/messages/count_tokens",
                json={
                    "model": "gateway-model-forbidden",
                    "messages": [{"role": "user", "content": "Count these tokens"}],
                },
                headers={"Authorization": f"Bearer {record.api_key}"},
            )

        self.assertEqual(response.status_code, 403)


def test_catalogs_apply_aliases_exclusions_and_video_filter():
    from types import SimpleNamespace
    from llm_gateway_core.api.v1.rules_editor import _build_gateway_docs_catalog, _build_playground_models

    loader = SimpleNamespace(
        fallback_rules={"chat/model": {}, "hidden/model": {}},
        fusion_rules={}, router_rules={}, providers_config={},
        operation_rules={"videos_generations": {"video/model": {}}, "audio_speech": {"speech/model": {}}},
        model_rules={"aliases": {"chat/alias": "chat/model", "video/alias": "video/model"},
                     "excluded_models": ["hidden/*", "speech/*"]},
    )
    docs = _build_gateway_docs_catalog(loader)
    assert docs["groups"]["videos"] == ["video/alias", "video/model"]
    assert docs["groups"]["chat"] == ["chat/alias", "chat/model"]
    assert docs["groups"]["audio_speech"] == []
    assert _build_gateway_docs_catalog(loader, {"video/alias"})["groups"]["videos"] == ["video/alias"]
    playground = _build_playground_models(loader)
    assert playground["chat"] == ["chat/alias", "chat/model"]
    assert playground["audio_speech"] == []


if __name__ == "__main__":
    unittest.main()
