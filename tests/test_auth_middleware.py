import hashlib
import hmac
import sqlite3
import time
import unittest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from fastapi.staticfiles import StaticFiles

from llm_gateway_core.api.auth_ui import auth_router
from llm_gateway_core.db.api_keys_db import ApiKeyRecord, ApiKeysDB
from llm_gateway_core.db.rejections_db import RejectionsDB
from llm_gateway_core.middleware import auth as auth_module
from llm_gateway_core.middleware.auth import (
    ApiKeyAuthMiddleware,
    MASTER_ONLY_REDIRECT_PATH,
    ROLE_USER,
    SESSION_COOKIE_NAME,
    api_key_auth,
    create_authenticated_session,
)
from llm_gateway_core.middleware.request_logging import RequestLoggingASGIMiddleware
from llm_gateway_core.services.active_requests import get_active_requests_registry
from llm_gateway_core.services.ip_blocklist import IpBlockGuard
from llm_gateway_core.db.ui_sessions_db import UiSessionsDB
from llm_gateway_core.services.ui_session_revocations import UiSessionRevocations
from tests._async_compat import run_async
from tests.runtime_test_support import bind_app_services


def build_test_app(**service_overrides: object) -> FastAPI:
    app = FastAPI()
    bind_app_services(app, **service_overrides)
    app.add_middleware(ApiKeyAuthMiddleware)
    app.add_middleware(RequestLoggingASGIMiddleware)
    app.include_router(auth_router)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.head("/health")
    async def health_head():
        return None

    @app.get("/static/test.js")
    async def static_asset():
        return {"status": "public"}

    @app.get("/v1/ui/rules-editor")
    async def ui_page():
        return {"status": "protected-ui"}

    @app.get("/v1/ui/usage-stats")
    async def usage_stats():
        return {"status": "protected-usage-stats"}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        active_records = get_active_requests_registry(request.app).list_records()
        return {
            "status": "protected-chat",
            "active_records": len(active_records),
            "active_request_id": getattr(request.state, "llmgateway_active_request_id", None),
        }

    @app.get("/v1/models")
    async def models():
        return {"status": "protected-models"}

    @app.get("/v1/config/providers")
    async def config():
        return {"status": "protected-config"}

    @app.get("/v1/openrouter/free-models")
    async def openrouter_free_models():
        return {"status": "protected-openrouter-free-models"}

    @app.post("/v1/ui/providers-config")
    async def providers_config():
        return {"status": "protected-providers-config"}

    @app.get("/v1/fallback-model-evals")
    async def fallback_model_evals():
        return {"status": "protected-fallback-model-evals"}

    @app.get("/v1/api/usage-records")
    async def stats():
        return {"status": "protected-stats"}

    @app.get("/docs")
    async def docs():
        return {"status": "protected-docs"}

    return app


def make_enabled_user_record(key_id: int = 7) -> ApiKeyRecord:
    return ApiKeyRecord(
        id=key_id,
        name="enabled-user",
        api_key="enabled-user-key",
        budget_usd=None,
        spent_usd=0.0,
        rpm=None,
        tpm=None,
        disabled=False,
    )


def api_keys_db_with_record(record: ApiKeyRecord) -> MagicMock:
    db = MagicMock(spec=ApiKeysDB)
    db.get_by_key.return_value = None
    db.get_by_id.return_value = record
    return db


class AuthMiddlewareTests(unittest.TestCase):
    def setUp(self):
        self.gateway_key_patchers = [
            patch("llm_gateway_core.middleware.auth.settings.gateway_api_key", "test-gateway-key"),
            patch("llm_gateway_core.api.auth_ui.settings.gateway_api_key", "test-gateway-key"),
            patch("llm_gateway_core.middleware.auth.settings.session_cookie_secure", False),
        ]
        for patcher in self.gateway_key_patchers:
            patcher.start()

        self.client = TestClient(build_test_app())

    def tearDown(self):
        self.client.close()
        for patcher in reversed(self.gateway_key_patchers):
            patcher.stop()

    def test_public_paths_and_root_redirect_without_session(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.head("/health").status_code, 200)
        self.assertEqual(self.client.get("/static/test.js").status_code, 200)

        response = self.client.get("/", headers={"Accept": "text/html"}, follow_redirects=False)
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/auth/login?next=/v1/ui/overview")

    def test_generated_images_mount_requires_auth_and_blocks_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_root = root / "images"
            research_root = images_root / "research-1"
            research_root.mkdir(parents=True)
            expected = b"\x89PNG\r\n\x1a\nverified"
            (research_root / "image.png").write_bytes(expected)
            (root / "secret.png").write_bytes(b"must-not-leak")
            app = build_test_app()
            app.mount(
                "/outputs/images",
                StaticFiles(directory=images_root, check_dir=False),
                name="test-outputs-images",
            )

            with TestClient(app) as client:
                unauthenticated = client.get(
                    "/outputs/images/research-1/image.png"
                )
                authenticated = client.get(
                    "/outputs/images/research-1/image.png",
                    headers={"Authorization": "Bearer test-gateway-key"},
                )
                traversal = client.get(
                    "/outputs/images/%2e%2e/secret.png",
                    headers={"Authorization": "Bearer test-gateway-key"},
                )

        self.assertEqual(unauthenticated.status_code, 401)
        self.assertEqual(authenticated.status_code, 200)
        self.assertEqual(authenticated.content, expected)
        self.assertEqual(traversal.status_code, 404)
        self.assertNotEqual(traversal.content, b"must-not-leak")

    def test_html_pages_redirect_to_login_without_session_but_api_stays_401(self):
        response = self.client.get(
            "/v1/ui/rules-editor",
            headers={"Accept": "text/html"},
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/auth/login?next=/v1/ui/rules-editor")

        docs_response = self.client.get("/docs", headers={"Accept": "text/html"}, follow_redirects=False)
        self.assertEqual(docs_response.status_code, 303)
        self.assertEqual(docs_response.headers["location"], "/auth/login?next=/docs")

        self.assertEqual(self.client.post("/v1/chat/completions", json={"model": "demo"}).status_code, 401)
        self.assertEqual(self.client.get("/v1/models").status_code, 401)
        self.assertEqual(self.client.get("/v1/config/providers").status_code, 401)
        self.assertEqual(self.client.get("/v1/api/usage-records").status_code, 401)

    def test_login_creates_session_cookie_and_allows_ui_without_bearer(self):
        login_response = self.client.post(
            "/auth/login",
            json={"api_key": "test-gateway-key", "next": "/v1/ui/usage-stats"},
        )
        self.assertEqual(login_response.status_code, 200)
        self.assertEqual(
            login_response.json(),
            {"redirect_to": "/v1/ui/usage-stats", "role": "master"},
        )
        self.assertIn(SESSION_COOKIE_NAME, self.client.cookies)

        self.assertEqual(self.client.get("/v1/ui/rules-editor").status_code, 200)

        root_response = self.client.get("/", headers={"Accept": "text/html"}, follow_redirects=False)
        self.assertEqual(root_response.status_code, 303)
        self.assertEqual(root_response.headers["location"], "/v1/ui/overview")

        login_page_response = self.client.get("/auth/login", headers={"Accept": "text/html"}, follow_redirects=False)
        self.assertEqual(login_page_response.status_code, 303)
        self.assertEqual(login_page_response.headers["location"], "/v1/ui/overview")

    def test_login_cookie_is_secure_by_default(self):
        app = build_test_app()
        with patch("llm_gateway_core.middleware.auth.settings.session_cookie_secure", True):
            with TestClient(app, base_url="https://testserver") as client:
                response = client.post(
                    "/auth/login",
                    json={"api_key": "test-gateway-key", "next": "/v1/ui/usage-stats"},
                )

        self.assertEqual(response.status_code, 200)
        set_cookie = response.headers["set-cookie"]
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=lax", set_cookie)
        self.assertIn("Secure", set_cookie)

    def test_login_cookie_secure_can_be_disabled_for_local_http(self):
        app = build_test_app()
        with patch("llm_gateway_core.middleware.auth.settings.session_cookie_secure", False):
            with TestClient(app) as client:
                response = client.post(
                    "/auth/login",
                    json={"api_key": "test-gateway-key", "next": "/v1/ui/usage-stats"},
                )

        self.assertEqual(response.status_code, 200)
        set_cookie = response.headers["set-cookie"]
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=lax", set_cookie)
        self.assertNotIn("Secure", set_cookie)

    def test_persistent_cookie_survives_new_client_instance(self):
        login_response = self.client.post(
            "/auth/login",
            json={"api_key": "test-gateway-key", "next": "/v1/ui/usage-stats"},
        )
        self.assertEqual(login_response.status_code, 200)
        session_cookie_value = self.client.cookies.get(SESSION_COOKIE_NAME)
        self.assertTrue(session_cookie_value)

        with TestClient(build_test_app()) as fresh_client:
            fresh_client.cookies.set(SESSION_COOKIE_NAME, session_cookie_value)

            ui_response = fresh_client.get("/v1/ui/usage-stats")
            root_response = fresh_client.get("/", headers={"Accept": "text/html"}, follow_redirects=False)

        self.assertEqual(ui_response.status_code, 200)
        self.assertEqual(root_response.status_code, 303)
        self.assertEqual(root_response.headers["location"], "/v1/ui/overview")

    def test_invalid_login_is_rejected(self):
        response = self.client.post(
            "/auth/login",
            json={"api_key": "wrong-key", "next": "/v1/ui/usage-stats"},
        )
        self.assertEqual(response.status_code, 401)
        payload = response.json()
        self.assertEqual(payload["detail"], "Invalid API Key")
        self.assertEqual(payload["error"]["message"], "Invalid API Key")
        self.assertEqual(payload["error"]["code"], "auth_invalid_api_key")
        self.assertIn(f"{SESSION_COOKIE_NAME}=", response.headers["set-cookie"])
        self.assertIn("Max-Age=0", response.headers["set-cookie"])

    def test_login_rejects_malformed_request_with_stable_code(self):
        requests = (
            {"content": "{", "headers": {"Content-Type": "application/json"}},
            {"json": []},
        )

        for request_kwargs in requests:
            with self.subTest(request_kwargs=request_kwargs):
                response = self.client.post("/auth/login", **request_kwargs)

                self.assertEqual(response.status_code, 400)
                payload = response.json()
                self.assertEqual(payload["detail"], "Request body must be a JSON object")
                self.assertEqual(
                    payload["error"]["message"],
                    "Request body must be a JSON object",
                )
                self.assertEqual(payload["error"]["code"], "auth_invalid_request")
                self.assertNotIn("set-cookie", response.headers)

    def test_invalid_login_records_auth_invalid_rejection(self):
        mock_db = MagicMock(spec=RejectionsDB)
        app = build_test_app(rejections_db=mock_db)

        with TestClient(app) as client:
            response = client.post(
                "/auth/login",
                json={"api_key": "wrong-key", "next": "/v1/ui/usage-stats"},
            )

        self.assertEqual(response.status_code, 401)
        mock_db.insert_rejection.assert_called()
        call_kwargs = mock_db.insert_rejection.call_args.kwargs
        self.assertEqual(call_kwargs["category"], "auth_invalid")
        self.assertEqual(call_kwargs["status_code"], 401)
        self.assertEqual(call_kwargs["path"], "/auth/login")

    def test_login_blocks_after_repeated_invalid_keys(self):
        guard = IpBlockGuard(max_failures=2, block_seconds=600.0)
        mock_db = MagicMock(spec=RejectionsDB)
        app = build_test_app(ip_block_guard=guard, rejections_db=mock_db)

        with TestClient(app) as client:
            for _ in range(2):
                response = client.post(
                    "/auth/login",
                    json={"api_key": "wrong-key", "next": "/v1/ui/usage-stats"},
                )
                self.assertEqual(response.status_code, 401)

            blocked = client.post(
                "/auth/login",
                json={"api_key": "test-gateway-key", "next": "/v1/ui/usage-stats"},
            )
            login_page = client.get("/auth/login")
            health = client.get("/health")
            static_asset = client.get("/static/test.js")

        self.assertEqual(blocked.status_code, 429)
        blocked_payload = blocked.json()
        self.assertEqual(
            blocked_payload["detail"],
            "Too many failed authentication attempts. Try again later.",
        )
        self.assertEqual(blocked_payload["error"]["code"], "auth_rate_limited")
        self.assertEqual(blocked.headers.get("Retry-After"), "600")
        self.assertNotIn("set-cookie", blocked.headers)
        self.assertEqual(login_page.status_code, 200)
        self.assertEqual(health.status_code, 200)
        self.assertEqual(static_asset.status_code, 200)
        categories = [call.kwargs["category"] for call in mock_db.insert_rejection.call_args_list]
        self.assertEqual(categories.count("auth_invalid"), 2)
        self.assertEqual(categories.count("ip_blocked"), 1)

    def test_disabled_login_records_key_disabled_and_counts_toward_ip_block(self):
        guard = IpBlockGuard(max_failures=1, block_seconds=600.0)
        mock_rejections_db = MagicMock(spec=RejectionsDB)
        mock_api_keys_db = MagicMock(spec=ApiKeysDB)
        mock_api_keys_db.get_by_key.return_value = ApiKeyRecord(
            id=7,
            name="disabled-key",
            api_key="disabled-key",
            budget_usd=None,
            spent_usd=0.0,
            rpm=None,
            tpm=None,
            disabled=True,
        )
        app = build_test_app(
            api_keys_db=mock_api_keys_db,
            ip_block_guard=guard,
            rejections_db=mock_rejections_db,
        )
        app.state.api_keys_db = object()
        app.state.ip_block_guard = object()

        with TestClient(app) as client:
            disabled_response = client.post("/auth/login", json={"api_key": "disabled-key"})
            blocked_response = client.post("/auth/login", json={"api_key": "test-gateway-key"})
        invalid_response = self.client.post("/auth/login", json={"api_key": "wrong-key"})

        self.assertEqual(disabled_response.status_code, 401)
        disabled_payload = disabled_response.json()
        self.assertEqual(disabled_payload["detail"], "Invalid API Key")
        self.assertEqual(disabled_payload["error"]["message"], "Invalid API Key")
        self.assertEqual(
            disabled_payload["error"]["code"],
            "auth_invalid_api_key",
        )
        self.assertEqual(
            disabled_payload["error"]["code"],
            invalid_response.json()["error"]["code"],
        )
        self.assertIn(
            f"{SESSION_COOKIE_NAME}=",
            disabled_response.headers["set-cookie"],
        )
        self.assertIn("Max-Age=0", disabled_response.headers["set-cookie"])
        self.assertEqual(blocked_response.status_code, 429)
        categories = [call.kwargs["category"] for call in mock_rejections_db.insert_rejection.call_args_list]
        self.assertEqual(categories, ["key_disabled", "ip_blocked"])

    def test_successful_login_resets_invalid_key_counter(self):
        guard = IpBlockGuard(max_failures=3, block_seconds=600.0)
        app = build_test_app(
            ip_block_guard=guard,
            rejections_db=MagicMock(spec=RejectionsDB),
        )

        with TestClient(app) as client:
            for _ in range(2):
                self.assertEqual(
                    client.post("/auth/login", json={"api_key": "wrong-key"}).status_code,
                    401,
                )
            self.assertEqual(
                client.post("/auth/login", json={"api_key": "test-gateway-key"}).status_code,
                200,
            )
            for _ in range(2):
                self.assertEqual(
                    client.post("/auth/login", json={"api_key": "wrong-key"}).status_code,
                    401,
                )
            self.assertEqual(
                client.post("/auth/login", json={"api_key": "test-gateway-key"}).status_code,
                200,
            )

    def test_sensitive_paths_accept_valid_bearer_token(self):
        headers = {"Authorization": "Bearer test-gateway-key", "Accept": "text/html"}
        self.assertEqual(self.client.post("/v1/chat/completions", json={"model": "demo"}, headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/v1/models", headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/v1/ui/rules-editor", headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/v1/openrouter/free-models", headers=headers).status_code, 200)

        root_response = self.client.get("/", headers=headers, follow_redirects=False)
        self.assertEqual(root_response.status_code, 303)
        self.assertEqual(root_response.headers["location"], "/auth/login?next=/v1/ui/overview")

    def test_usage_producing_request_is_active_during_handler_and_finished_after_response(self):
        response = self.client.post(
            "/v1/chat/completions",
            json={"model": "demo"},
            headers={"Authorization": "Bearer test-gateway-key"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["active_records"], 1)
        self.assertTrue(response.json()["active_request_id"])
        self.assertEqual(get_active_requests_registry(self.client.app).list_records(), [])

    def test_sensitive_paths_reject_invalid_authorization_formats(self):
        invalid_headers = [
            {"Authorization": "Bearer"},
            {"Authorization": "Bearer    "},
            {"Authorization": "Foo Bearer test-gateway-key"},
            {"Authorization": "Bearer test-gateway-key extra"},
            {"Authorization": "Basic test-gateway-key"},
            {"Authorization": "Token test-gateway-key"},
            {"Authorization": "Bearertest-gateway-key"},
        ]

        for headers in invalid_headers:
            with self.subTest(headers=headers):
                self.assertEqual(
                    self.client.get("/v1/models", headers=headers).status_code,
                    401,
                )

    def test_sensitive_paths_accept_case_insensitive_bearer_scheme(self):
        valid_headers = [
            {"Authorization": "bearer test-gateway-key"},
            {"Authorization": "Bearer     test-gateway-key"},
        ]

        for headers in valid_headers:
            with self.subTest(headers=headers):
                self.assertEqual(
                    self.client.get("/v1/models", headers=headers).status_code,
                    200,
                )

    def test_openrouter_free_models_status_is_master_only(self):
        record = make_enabled_user_record()
        app = build_test_app(api_keys_db=api_keys_db_with_record(record))
        with TestClient(app) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=record.id),
            )

            response = client.get("/v1/openrouter/free-models")

        self.assertEqual(response.status_code, 403)
        self.assertEqual(
            response.json(),
            {"detail": "This endpoint is reserved for the master API key"},
        )

    def test_config_editor_legacy_and_eval_paths_are_master_only(self):
        record = make_enabled_user_record()
        app = build_test_app(api_keys_db=api_keys_db_with_record(record))
        with TestClient(app) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=record.id),
            )

            providers_response = client.post(
                "/v1/ui/providers-config",
                content="[]",
                headers={"Origin": "http://testserver"},
            )
            eval_response = client.get("/v1/fallback-model-evals")

        self.assertEqual(providers_response.status_code, 403)
        self.assertEqual(eval_response.status_code, 403)
        self.assertEqual(
            providers_response.json(),
            {"detail": "This endpoint is reserved for the master API key"},
        )
        self.assertEqual(
            eval_response.json(),
            {"detail": "This endpoint is reserved for the master API key"},
        )

    def test_unauthenticated_api_request_records_auth_invalid_rejection(self):
        mock_db = MagicMock(spec=RejectionsDB)
        app = build_test_app(rejections_db=mock_db)

        with TestClient(app) as client:
            response = client.get("/v1/models")

        self.assertEqual(response.status_code, 401)
        mock_db.insert_rejection.assert_called()
        call_kwargs = mock_db.insert_rejection.call_args.kwargs
        self.assertEqual(call_kwargs["category"], "auth_invalid")
        self.assertEqual(call_kwargs["status_code"], 401)

    def test_invalid_bearer_token_records_auth_invalid_rejection(self):
        mock_db = MagicMock(spec=RejectionsDB)
        app = build_test_app(rejections_db=mock_db)

        with TestClient(app) as client:
            response = client.get(
                "/v1/models",
                headers={"Authorization": "Bearer totally-wrong-key"},
            )

        self.assertEqual(response.status_code, 403)
        mock_db.insert_rejection.assert_called()
        call_kwargs = mock_db.insert_rejection.call_args.kwargs
        self.assertEqual(call_kwargs["category"], "auth_invalid")
        self.assertEqual(call_kwargs["status_code"], 403)

    def test_master_only_path_for_user_role_records_master_only_rejection(self):
        mock_db = MagicMock(spec=RejectionsDB)
        record = make_enabled_user_record()
        app = build_test_app(
            api_keys_db=api_keys_db_with_record(record),
            rejections_db=mock_db,
        )

        session = create_authenticated_session(role=ROLE_USER, key_id=record.id)
        with TestClient(app) as client:
            client.cookies.set(SESSION_COOKIE_NAME, session)
            response = client.get("/v1/openrouter/free-models")

        self.assertEqual(response.status_code, 403)
        mock_db.insert_rejection.assert_called()
        call_kwargs = mock_db.insert_rejection.call_args.kwargs
        self.assertEqual(call_kwargs["category"], "master_only")
        self.assertEqual(call_kwargs["status_code"], 403)

    def test_master_only_ui_navigation_for_user_role_redirects_to_access_denied_page(self):
        record = make_enabled_user_record()
        app = build_test_app(api_keys_db=api_keys_db_with_record(record))

        with TestClient(app) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=record.id),
            )
            response = client.get(
                "/v1/ui/rules-editor",
                headers={"Accept": "text/html"},
                follow_redirects=False,
            )

        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], MASTER_ONLY_REDIRECT_PATH)
        self.assertEqual(MASTER_ONLY_REDIRECT_PATH, "/v1/ui/access-denied?reason=master-only")

    def test_master_role_is_never_redirected_to_access_denied_and_can_open_it_directly(self):
        with TestClient(build_test_app()) as client:
            client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session())

            rules_response = client.get(
                "/v1/ui/rules-editor",
                headers={"Accept": "text/html"},
                follow_redirects=False,
            )
            access_denied_response = client.get(
                "/v1/ui/access-denied",
                headers={"Accept": "text/html"},
            )

        self.assertEqual(rules_response.status_code, 200)
        self.assertEqual(access_denied_response.status_code, 200)
        self.assertIn("text/html", access_denied_response.headers["content-type"])

    def test_user_role_can_open_access_denied_page_directly(self):
        record = make_enabled_user_record()
        app = build_test_app(api_keys_db=api_keys_db_with_record(record))

        with TestClient(app) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=record.id),
            )
            response = client.get("/v1/ui/access-denied", headers={"Accept": "text/html"})

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])

    def test_optional_auth_paths_ignore_bearer_headers_and_do_not_bypass_ip_block(self):
        guard = IpBlockGuard(max_failures=1, block_seconds=600.0)
        mock_api_keys_db = MagicMock(spec=ApiKeysDB)
        mock_api_keys_db.get_by_key.return_value = None
        app = build_test_app(api_keys_db=mock_api_keys_db, ip_block_guard=guard)

        with TestClient(app) as client:
            # Probing "/" or "GET /auth/login" with Bearer tokens must not authenticate
            # or touch api_keys_db (closes IpBlockGuard bypass via optional-auth routes).
            root_resp = client.get(
                "/",
                headers={"Authorization": "Bearer test-gateway-key", "Accept": "text/html"},
                follow_redirects=False,
            )
            login_resp = client.get(
                "/auth/login",
                headers={"Authorization": "Bearer test-gateway-key", "Accept": "text/html"},
                follow_redirects=False,
            )
            probe_resp = client.get(
                "/",
                headers={"Authorization": "Bearer guess-virtual-key"},
                follow_redirects=False,
            )

        self.assertEqual(root_resp.status_code, 303)
        self.assertEqual(root_resp.headers["location"], "/auth/login?next=/v1/ui/overview")
        self.assertEqual(login_resp.status_code, 200)
        self.assertEqual(probe_resp.status_code, 303)
        mock_api_keys_db.get_by_key.assert_not_called()

    def test_static_prefix_skips_authentication_completely(self):
        mock_api_keys_db = MagicMock(spec=ApiKeysDB)
        app = build_test_app(api_keys_db=mock_api_keys_db)
        observed_auth = []

        @app.get("/static/probe.js")
        async def static_probe(request: Request):
            observed_auth.append(
                (request.state.gateway_authenticated, request.state.gateway_auth_source)
            )
            return {"ok": True}

        with TestClient(app) as client:
            client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session())
            resp = client.get(
                "/static/probe.js",
                headers={"Authorization": "Bearer some-virtual-key"},
            )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(observed_auth, [(False, None)])
        mock_api_keys_db.get_by_key.assert_not_called()
        mock_api_keys_db.get_by_id.assert_not_called()

    def test_session_mutating_requests_require_valid_csrf_origin(self):
        mock_db = MagicMock(spec=RejectionsDB)
        app = build_test_app(rejections_db=mock_db)

        with TestClient(app) as client:
            client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session())

            # Missing both Sec-Fetch-Site and Origin -> 403 csrf_invalid
            missing_resp = client.post("/v1/ui/providers-config", content="[]")
            # Cross-site Sec-Fetch-Site -> 403 csrf_invalid
            cross_site_resp = client.post(
                "/v1/ui/providers-config",
                content="[]",
                headers={"Sec-Fetch-Site": "cross-site", "Origin": "http://testserver"},
            )
            # Mismatched Origin -> 403 csrf_invalid
            bad_origin_resp = client.post(
                "/v1/ui/providers-config",
                content="[]",
                headers={"Origin": "https://evil.example"},
            )
            # Valid Sec-Fetch-Site: same-origin -> 200
            same_origin_fetch = client.post(
                "/v1/ui/providers-config",
                content="[]",
                headers={"Sec-Fetch-Site": "same-origin"},
            )
            # Valid Origin matching Host -> 200
            matching_origin = client.post(
                "/v1/ui/providers-config",
                content="[]",
                headers={"Origin": "http://testserver"},
            )
            # Safe GET with session and no Origin -> 200
            safe_get = client.get("/v1/ui/rules-editor")

        self.assertEqual(missing_resp.status_code, 403)
        self.assertEqual(cross_site_resp.status_code, 403)
        self.assertEqual(bad_origin_resp.status_code, 403)
        self.assertEqual(same_origin_fetch.status_code, 200)
        self.assertEqual(matching_origin.status_code, 200)
        self.assertEqual(safe_get.status_code, 200)
        csrf_calls = [
            call.kwargs
            for call in mock_db.insert_rejection.call_args_list
            if call.kwargs.get("category") == "csrf_invalid"
        ]
        self.assertEqual(len(csrf_calls), 3)
        self.assertTrue(all(call["status_code"] == 403 for call in csrf_calls))

    def test_bearer_mutating_requests_do_not_require_csrf_origin(self):
        response = self.client.post(
            "/v1/ui/providers-config",
            content="[]",
            headers={"Authorization": "Bearer test-gateway-key"},
        )
        self.assertEqual(response.status_code, 200)


SAME_ORIGIN = {"Sec-Fetch-Site": "same-origin"}
HTML_ACCEPT = {"Accept": "text/html"}


def _session_set_cookies(response) -> list[str]:
    return [
        value
        for value in response.headers.get_list("set-cookie")
        if value.startswith(f"{SESSION_COOKIE_NAME}=")
    ]


def _cookie_value(set_cookie_header: str) -> str:
    return set_cookie_header.split(";", 1)[0].split("=", 1)[1].strip('"')


class UiSessionRevocationTests(unittest.TestCase):
    def setUp(self):
        self.patchers = [
            patch("llm_gateway_core.middleware.auth.settings.gateway_api_key", "test-gateway-key"),
            patch("llm_gateway_core.api.auth_ui.settings.gateway_api_key", "test-gateway-key"),
            patch("llm_gateway_core.middleware.auth.settings.session_cookie_secure", False),
        ]
        for patcher in self.patchers:
            patcher.start()
        self.sessions = UiSessionRevocations.load(UiSessionsDB(), now=int(time.time()))

    def tearDown(self):
        for patcher in reversed(self.patchers):
            patcher.stop()

    def _client(self, **overrides: object) -> TestClient:
        return TestClient(build_test_app(ui_session_revocations=self.sessions, **overrides))

    def _login(self, client: TestClient) -> str:
        response = client.post("/auth/login", json={"api_key": "test-gateway-key"})
        self.assertEqual(response.status_code, 200)
        return client.cookies[SESSION_COOKIE_NAME]

    def _old_session(self, **kwargs: object) -> str:
        sixteen_days_ago = time.time() - 16 * 24 * 60 * 60
        with patch("llm_gateway_core.middleware.auth.time.time", return_value=sixteen_days_ago):
            return create_authenticated_session(**kwargs)

    def test_logout_revokes_the_presented_session_cookie(self):
        with self._client() as client:
            cookie = self._login(client)
            logout = client.post("/auth/logout", headers=SAME_ORIGIN)
            self.assertEqual(logout.status_code, 200)

            client.cookies.set(SESSION_COOKIE_NAME, cookie)
            api_response = client.get("/v1/ui/usage-stats")
            html_response = client.get(
                "/v1/ui/usage-stats", headers=HTML_ACCEPT, follow_redirects=False
            )

        self.assertEqual(api_response.status_code, 401)
        self.assertEqual(html_response.status_code, 303)
        self.assertTrue(html_response.headers["location"].startswith("/auth/login"))

    def test_logout_requires_csrf_origin(self):
        with self._client() as client:
            cookie = self._login(client)
            logout = client.post("/auth/logout")
            client.cookies.set(SESSION_COOKIE_NAME, cookie)
            after = client.get("/v1/ui/usage-stats")

        self.assertEqual(logout.status_code, 403)
        self.assertEqual(after.status_code, 200)

    def test_logout_db_failure_returns_500_and_keeps_cookie(self):
        with self._client() as client:
            cookie = self._login(client)
            with patch.object(
                self.sessions._db,
                "insert_revocation",
                side_effect=sqlite3.OperationalError("database is locked"),
            ):
                with TestClient(
                    build_test_app(ui_session_revocations=self.sessions),
                    raise_server_exceptions=False,
                ) as failing_client:
                    failing_client.cookies.set(SESSION_COOKIE_NAME, cookie)
                    logout = failing_client.post("/auth/logout", headers=SAME_ORIGIN)
            after = client.get("/v1/ui/usage-stats")

        self.assertEqual(logout.status_code, 500)
        self.assertEqual(_session_set_cookies(logout), [])
        self.assertEqual(after.status_code, 200)

    def test_logout_all_invalidates_every_session_including_current(self):
        record = make_enabled_user_record()
        with self._client(api_keys_db=api_keys_db_with_record(record)) as client:
            master_cookie = create_authenticated_session(generation=self.sessions.generation)
            user_cookie = create_authenticated_session(
                role=ROLE_USER, key_id=record.id, generation=self.sessions.generation
            )
            client.cookies.set(SESSION_COOKIE_NAME, user_cookie)
            self.assertEqual(client.get("/v1/ui/usage-stats").status_code, 200)

            client.cookies.set(SESSION_COOKIE_NAME, master_cookie)
            logout_all = client.post("/auth/logout-all", headers=SAME_ORIGIN)
            self.assertEqual(logout_all.status_code, 200)
            self.assertIn("redirect_to", logout_all.json())
            self.assertEqual(len(_session_set_cookies(logout_all)), 1)

            client.cookies.set(SESSION_COOKIE_NAME, master_cookie)
            master_after = client.get("/v1/ui/usage-stats")
            client.cookies.set(SESSION_COOKIE_NAME, user_cookie)
            user_after = client.get("/v1/ui/usage-stats")

            client.cookies.clear()
            self._login(client)
            fresh = client.get("/v1/ui/usage-stats")

        self.assertEqual(master_after.status_code, 401)
        self.assertEqual(user_after.status_code, 401)
        self.assertEqual(fresh.status_code, 200)
        self.assertEqual(self.sessions.generation, 1)

    def test_logout_all_is_master_only(self):
        record = make_enabled_user_record()
        rejections_db = MagicMock(spec=RejectionsDB)
        with self._client(
            api_keys_db=api_keys_db_with_record(record), rejections_db=rejections_db
        ) as client:
            client.cookies.set(
                SESSION_COOKIE_NAME,
                create_authenticated_session(role=ROLE_USER, key_id=record.id),
            )
            response = client.post("/auth/logout-all", headers=SAME_ORIGIN)

        self.assertEqual(response.status_code, 403)
        categories = [
            call.kwargs["category"] for call in rejections_db.insert_rejection.call_args_list
        ]
        self.assertIn("master_only", categories)
        self.assertEqual(self.sessions.generation, 0)

    def test_logout_all_requires_csrf_origin(self):
        rejections_db = MagicMock(spec=RejectionsDB)
        with self._client(rejections_db=rejections_db) as client:
            client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session())
            response = client.post("/auth/logout-all")

        self.assertEqual(response.status_code, 403)
        categories = [
            call.kwargs["category"] for call in rejections_db.insert_rejection.call_args_list
        ]
        self.assertIn("csrf_invalid", categories)
        self.assertEqual(self.sessions.generation, 0)

    def test_legacy_six_part_cookie_is_rejected(self):
        issued_at = int(time.time())
        expires_at = issued_at + auth_module.SESSION_TTL_SECONDS
        nonce = "legacy-nonce"
        payload = f"{issued_at}.{expires_at}.{nonce}.master.".encode()
        signature = hmac.new(
            auth_module._get_session_hmac_secret(), payload, hashlib.sha256
        ).hexdigest()
        legacy_cookie = f"{issued_at}.{expires_at}.{nonce}.master..{signature}"

        with self._client() as client:
            client.cookies.set(SESSION_COOKIE_NAME, legacy_cookie)
            api_response = client.get("/v1/ui/usage-stats")
            client.cookies.set(SESSION_COOKIE_NAME, legacy_cookie)
            html_response = client.get(
                "/v1/ui/usage-stats", headers=HTML_ACCEPT, follow_redirects=False
            )

        self.assertEqual(api_response.status_code, 401)
        self.assertEqual(html_response.status_code, 303)
        self.assertEqual(len(_session_set_cookies(html_response)), 1)

    def test_non_canonical_numeric_cookie_fields_are_rejected_with_401(self):
        valid = create_authenticated_session().split(".")
        malformed = [
            "1.2.\u00b2.n.master..s",
            ".".join([valid[0], valid[1], "\u00b2", *valid[3:]]),
            ".".join(["+" + valid[0], *valid[1:]]),
            ".".join([valid[0], valid[1], "00", *valid[3:]]),
            ".".join([*valid[:5], "\u00b2", valid[6]]),
        ]
        with self._client() as client:
            statuses = []
            for cookie in malformed:
                client.cookies.clear()
                response = client.get(
                    "/v1/ui/usage-stats",
                    # Raw latin-1 bytes: "²" arrives as \xb2, as from a browser.
                    headers={"Cookie": f"{SESSION_COOKIE_NAME}={cookie}".encode("latin-1")},
                )
                statuses.append(response.status_code)

        self.assertEqual(statuses, [401] * len(malformed))

    def test_oversized_numeric_cookie_fields_are_rejected_not_500(self):
        # int() refuses strings over 4300 digits; such a cookie must be a plain 401/303.
        huge = "9" * 5000
        cookie = f"{huge}.{huge}.0.n.master..sig"
        with self._client() as client:
            client.cookies.set(SESSION_COOKIE_NAME, cookie)
            api_response = client.get("/v1/ui/usage-stats")
            client.cookies.set(SESSION_COOKIE_NAME, cookie)
            html_response = client.get(
                "/v1/ui/usage-stats", headers=HTML_ACCEPT, follow_redirects=False
            )

        self.assertEqual(api_response.status_code, 401)
        self.assertEqual(html_response.status_code, 303)

    def test_session_is_renewed_when_less_than_half_ttl_remains(self):
        old_cookie = self._old_session()
        with self._client() as client:
            client.cookies.set(SESSION_COOKIE_NAME, old_cookie)
            response = client.get("/v1/ui/usage-stats")

        self.assertEqual(response.status_code, 200)
        renewals = _session_set_cookies(response)
        self.assertEqual(len(renewals), 1)
        self.assertIn("Max-Age=2592000", renewals[0])
        old_parts = old_cookie.split(".")
        new_parts = _cookie_value(renewals[0]).split(".")
        self.assertEqual(len(new_parts), 7)
        self.assertEqual(new_parts[2:6], old_parts[2:6])
        self.assertGreater(int(new_parts[1]), int(old_parts[1]))
        self.assertTrue(auth_module._has_valid_session(_cookie_value(renewals[0])))

    def test_fresh_session_is_not_renewed(self):
        with self._client() as client:
            client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session())
            response = client.get("/v1/ui/usage-stats")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get_list("set-cookie"), [])

    def test_renewal_does_not_override_logout_cookie_clearing(self):
        with self._client() as client:
            client.cookies.set(SESSION_COOKIE_NAME, self._old_session())
            response = client.post("/auth/logout", headers=SAME_ORIGIN)

        self.assertEqual(response.status_code, 200)
        cookies = _session_set_cookies(response)
        self.assertEqual(len(cookies), 1)
        self.assertIn("Max-Age=0", cookies[0])

    def test_revoked_nonce_cannot_be_renewed(self):
        old_cookie = self._old_session()
        with self._client() as client:
            client.cookies.set(SESSION_COOKIE_NAME, old_cookie)
            self.assertEqual(
                client.post("/auth/logout", headers=SAME_ORIGIN).status_code, 200
            )
            client.cookies.set(SESSION_COOKIE_NAME, old_cookie)
            response = client.get("/v1/ui/usage-stats")

        self.assertEqual(response.status_code, 401)
        self.assertEqual(_session_set_cookies(response), [])

    def test_functional_adapter_also_renews_sessions(self):
        app = FastAPI()
        bind_app_services(app, ui_session_revocations=self.sessions)
        app.middleware("http")(api_key_auth)

        @app.get("/v1/ui/usage-stats")
        async def usage_stats():
            return {"status": "ok"}

        with TestClient(app) as client:
            client.cookies.set(SESSION_COOKIE_NAME, self._old_session())
            response = client.get("/v1/ui/usage-stats")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(_session_set_cookies(response)), 1)


if __name__ == "__main__":
    unittest.main()


def test_disabled_key_audit_filters_both_headers_and_unknown(tmp_path):
    keys = ApiKeysDB(db_filename=str(tmp_path / "keys.db"))
    rejections = RejectionsDB(db_filename=str(tmp_path / "rejections.db"))
    key = keys.create(name="disabled")
    keys.update_accounting_key(key.id, changes={"disabled": True})
    app = build_test_app(api_keys_db=keys, rejections_db=rejections)
    with TestClient(app) as client:
        for path, headers in (("/v1/models", {"Authorization": f"Bearer {key.api_key}"}),
                              ("/v1/models", {"x-api-key": key.api_key})):
            response = client.get(path, headers=headers)
            assert response.status_code == 403
            assert response.json() == {"detail": "api_key_disabled"}
        assert client.get("/v1/models", headers={"Authorization": "Bearer unknown"}).status_code == 403
    items, total = run_async(rejections.get_rejections(api_key_id=key.id))
    assert total == 2 and all(item["category"] == "key_disabled" for item in items)
    items, total = run_async(rejections.get_rejections(api_key_unattributed=True))
    assert total == 1 and items[0]["category"] == "auth_invalid"


def test_disabled_session_page_links_to_login(tmp_path):
    keys = ApiKeysDB(db_filename=str(tmp_path / "keys.db"))
    key = keys.create(name="disabled")
    keys.update_accounting_key(key.id, changes={"disabled": True})
    app = build_test_app(api_keys_db=keys)
    with TestClient(app) as client:
        client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session(role=ROLE_USER, key_id=key.id))
        page = client.get("/v1/ui/rules-editor", headers={"Accept": "text/html", "Accept-Language": "ru"})
        assert page.status_code == 403
        assert 'data-i18n="common:access.disabled.title"' in page.text
        assert 'href="/auth/login?next=/v1/ui/rules-editor"' in page.text
        login = client.get("/auth/login?next=/v1/ui/rules-editor", headers={"Accept": "text/html"}, follow_redirects=False)
        assert login.status_code == 200
