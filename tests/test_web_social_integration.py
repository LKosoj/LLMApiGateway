from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

import main
from llm_gateway_core.api.v1 import web_adapters
from llm_gateway_core.config.loader import ConfigLoader
from tests.web_accounting_test_support import install_web_accounting_passthrough

VALID_PROVIDERS_TEXT = """
[
  {
    "openai": {
      "baseUrl": "https://openai.example/v1",
      "apikey": "DIRECT-KEY"
    }
  }
]
""".strip()

VALID_FALLBACK_RULES_TEXT = """
[
  {
    "gateway_model_name": "llmgateway/light_model",
    "fallback_models": [
      {
        "provider": "openai",
        "model": "gpt-4o-mini"
      }
    ],
    "rotate_models": false
  }
]
""".strip()

VALID_OPERATION_RULES_TEXT = """
{
  "web_search": [
    {
      "gateway_model_name": "llmgateway/web-search",
      "query_model": "llmgateway/light_model"
    }
  ],
  "web_read": [
    {
      "gateway_model_name": "llmgateway/web-read"
    }
  ]
}
""".strip()

X_URL = "https://x.com/someuser/status/1234567890"
REDDIT_URL = "https://www.reddit.com/r/python/comments/abc123/some_thread/"


class _FakeApiKeysDB:
    @property
    def db_path(self) -> Path:
        return main.resolve_db_dir() / "tokens_usage.db"

    def get_by_key(self, api_key: str):
        return None

    def record_spent(self, key_id: int, amount: float) -> None:
        return None


class _FakeCleanupTask:
    def cancel(self):
        return None

    def __await__(self):
        async def _done():
            return None

        return _done().__await__()


def _article(url: str, content: str, title: str = "Reader Title") -> dict:
    return {"url": url, "title": title, "content": content}


class WebSocialIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.fallback_provider_patcher = patch.object(main.settings, "fallback_provider", "openai")
        self.fallback_provider_patcher.start()
        self.addCleanup(self.fallback_provider_patcher.stop)
        self.temp_dir = tempfile.TemporaryDirectory()
        providers_path = Path(self.temp_dir.name) / "providers.json"
        rules_path = Path(self.temp_dir.name) / "models_fallback_rules.json"
        operation_rules_path = Path(self.temp_dir.name) / "models_operation_rules.json"
        providers_path.write_text(VALID_PROVIDERS_TEXT, encoding="utf-8")
        rules_path.write_text(VALID_FALLBACK_RULES_TEXT, encoding="utf-8")
        operation_rules_path.write_text(VALID_OPERATION_RULES_TEXT, encoding="utf-8")
        self.config_loader = ConfigLoader(
            providers_filename=str(providers_path),
            fallback_rules_filename=str(rules_path),
            operation_rules_filename=str(operation_rules_path),
        )
        self.config_loader.load_providers()
        self.config_loader.load_fallback_rules()
        self.config_loader.load_operation_rules()
        config_update_coordinator = Mock()
        config_update_coordinator.close = AsyncMock()
        coordinator_patcher = patch("main.ConfigUpdateCoordinator", return_value=config_update_coordinator)
        coordinator_patcher.start()
        self.addCleanup(coordinator_patcher.stop)

    def tearDown(self):
        self.temp_dir.cleanup()

    @contextmanager
    def _client(
        self,
        *,
        x_result=None,
        reddit_result=None,
        direct_result=None,
        cloak_result=None,
        paid_adapters: dict | None = None,
        social_enabled: bool = True,
    ):
        fake_http_client = Mock()
        fake_http_client.post = AsyncMock()
        fake_http_client.get = AsyncMock()
        fake_http_client.aclose = AsyncMock()
        paid_adapters = paid_adapters if paid_adapters is not None else {}
        read_x_post = AsyncMock(return_value=x_result)
        read_reddit_thread = AsyncMock(return_value=reddit_result)
        direct_fetch = AsyncMock(return_value=direct_result)
        cloak_fetch = AsyncMock(return_value=cloak_result)

        with ExitStack() as stack:
            install_web_accounting_passthrough(stack)
            stack.enter_context(patch("main.ConfigLoader", return_value=self.config_loader))
            stack.enter_context(
                patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient", return_value=fake_http_client)
            )
            stack.enter_context(patch("main.TokensUsageDB"))
            stack.enter_context(patch("main.ApiKeysDB", return_value=_FakeApiKeysDB()))
            stack.enter_context(patch("main.start_usage_stats_cleanup_task", return_value=_FakeCleanupTask()))
            stack.enter_context(patch.object(main.settings, "gateway_api_key", "test-gateway-key"))
            stack.enter_context(patch.object(main.settings, "fallback_provider", "openai"))
            stack.enter_context(patch.object(main.settings, "verify_models_on_startup", "off"))
            stack.enter_context(patch.object(main.settings, "proxy_url", None))
            stack.enter_context(
                patch.object(main.settings, "tavily_api_key", "dummy-tavily" if "tavily" in paid_adapters else None)
            )
            stack.enter_context(
                patch.object(main.settings, "jina_api_key", "dummy-jina" if "jina" in paid_adapters else None)
            )
            stack.enter_context(
                patch.object(main.settings, "zai_api_key", "dummy-zai" if "zai" in paid_adapters else None)
            )
            stack.enter_context(patch.object(main.settings, "web_read_social_enabled", social_enabled))
            stack.enter_context(patch.object(web_adapters, "read_x_post", read_x_post))
            stack.enter_context(patch.object(web_adapters, "read_reddit_thread", read_reddit_thread))
            stack.enter_context(patch.object(web_adapters, "_direct_http_fetch", direct_fetch))
            stack.enter_context(patch.object(web_adapters, "_cloakbrowser_fetch", cloak_fetch))
            stack.enter_context(patch.dict(web_adapters._READ_ADAPTERS, paid_adapters, clear=False))
            with TestClient(main.app) as client:
                yield client, read_x_post, read_reddit_thread, direct_fetch, cloak_fetch

    def _read(self, client, url: str):
        return client.post(
            "/v1/web/read",
            json={"model": "llmgateway/web-read", "url": url},
            headers={"Authorization": "Bearer test-gateway-key"},
        )

    def test_x_url_served_by_fxtwitter_first(self):
        zai = AsyncMock(return_value=_article(X_URL, "paid content"))
        with self._client(
            x_result=_article(X_URL, "tweet text by @someuser", title="someuser on X"),
            paid_adapters={"zai": zai},
        ) as (client, read_x, read_reddit, direct, cloak):
            response = self._read(client, X_URL)

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["content"], "tweet text by @someuser")
        self.assertEqual(payload["title"], "someuser on X")
        read_x.assert_awaited_once()
        direct.assert_not_awaited()
        cloak.assert_not_awaited()
        read_reddit.assert_not_awaited()
        zai.assert_not_awaited()

    def test_x_reader_none_falls_back_to_paid_adapter(self):
        # USER RULE: a social reader failure must never end the request; the paid
        # adapter is called and its result is returned.
        zai = AsyncMock(return_value=_article(X_URL, "paid fallback content"))
        with self._client(x_result=None, paid_adapters={"zai": zai}) as (
            client,
            read_x,
            _read_reddit,
            direct,
            cloak,
        ):
            response = self._read(client, X_URL)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"], "paid fallback content")
        read_x.assert_awaited_once()
        direct.assert_awaited_once_with(X_URL)
        self.assertEqual(cloak.await_count, 0)
        zai.assert_awaited_once()

    def test_x_reader_empty_content_falls_back_to_paid_adapter(self):
        zai = AsyncMock(return_value=_article(X_URL, "paid fallback content"))
        with self._client(x_result=_article(X_URL, "   "), paid_adapters={"zai": zai}) as (
            client,
            _read_x,
            _read_reddit,
            _direct,
            _cloak,
        ):
            response = self._read(client, X_URL)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"], "paid fallback content")
        zai.assert_awaited_once()

    def test_reddit_comment_url_reads_specific_comment_before_generic_page(self):
        url = REDDIT_URL + "c1/"
        with self._client(
            direct_result=_article(url, "generic page"),
            reddit_result=_article(url, "specific comment and replies"),
        ) as (client, _read_x, read_reddit, direct, cloak):
            response = self._read(client, url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"], "specific comment and replies")
        read_reddit.assert_awaited_once()
        direct.assert_not_awaited()
        cloak.assert_not_awaited()

    def test_unavailable_targeted_social_read_does_not_return_generic_page(self):
        for url in (REDDIT_URL + "c1/", X_URL.replace("/status/", "/article/")):
            with self.subTest(url=url):
                with self._client(direct_result=_article(url, "generic page")) as (
                    client, _read_x, _read_reddit, direct, cloak
                ):
                    response = self._read(client, url)

                self.assertEqual(response.status_code, 503)
                direct.assert_not_awaited()
                cloak.assert_not_awaited()

    def test_reddit_direct_fail_uses_arctic_shift(self):
        zai = AsyncMock(return_value=_article(REDDIT_URL, "paid content"))
        with self._client(
            reddit_result=_article(REDDIT_URL, "post body + top comments", title="r/python thread"),
            paid_adapters={"zai": zai},
        ) as (client, read_x, read_reddit, direct, cloak):
            response = self._read(client, REDDIT_URL)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"], "post body + top comments")
        direct.assert_awaited_once_with(REDDIT_URL)
        read_reddit.assert_awaited_once()
        read_x.assert_not_awaited()
        cloak.assert_not_awaited()
        zai.assert_not_awaited()

    def test_reddit_direct_success_skips_arctic_shift(self):
        with self._client(
            direct_result=_article(REDDIT_URL, "fresh direct content"),
            reddit_result=_article(REDDIT_URL, "archive content"),
        ) as (client, _read_x, read_reddit, _direct, _cloak):
            response = self._read(client, REDDIT_URL)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"], "fresh direct content")
        read_reddit.assert_not_awaited()

    def test_reddit_arctic_none_falls_back_to_cloakbrowser(self):
        with self._client(
            reddit_result=None,
            cloak_result=_article(REDDIT_URL, "rendered content"),
        ) as (client, _read_x, read_reddit, _direct, cloak):
            response = self._read(client, REDDIT_URL)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"], "rendered content")
        read_reddit.assert_awaited_once()
        cloak.assert_awaited_once_with(REDDIT_URL)

    def test_reddit_arctic_none_falls_back_to_paid_before_cloakbrowser(self):
        zai = AsyncMock(return_value=_article(REDDIT_URL, "paid fallback content"))
        with self._client(reddit_result=None, paid_adapters={"zai": zai}) as (
            client,
            _read_x,
            read_reddit,
            _direct,
            cloak,
        ):
            response = self._read(client, REDDIT_URL)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"], "paid fallback content")
        read_reddit.assert_awaited_once()
        self.assertEqual(cloak.await_count, 0)
        zai.assert_awaited_once()

    def test_flag_off_keeps_legacy_chain_for_social_urls(self):
        zai = AsyncMock(return_value=_article(X_URL, "paid content"))
        with self._client(
            x_result=_article(X_URL, "tweet text"),
            reddit_result=_article(REDDIT_URL, "archive content"),
            paid_adapters={"zai": zai},
            social_enabled=False,
        ) as (client, read_x, read_reddit, direct, cloak):
            x_response = self._read(client, X_URL)
            reddit_response = self._read(client, REDDIT_URL)

        self.assertEqual(x_response.status_code, 200)
        self.assertEqual(x_response.json()["content"], "paid content")
        self.assertEqual(reddit_response.status_code, 200)
        self.assertEqual(reddit_response.json()["content"], "paid content")
        read_x.assert_not_awaited()
        read_reddit.assert_not_awaited()
        self.assertEqual(direct.await_count, 2)
        self.assertEqual(cloak.await_count, 0)
        self.assertEqual(zai.await_count, 2)


if __name__ == "__main__":
    unittest.main()
