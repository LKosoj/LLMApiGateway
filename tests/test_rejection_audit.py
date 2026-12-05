"""Unit tests for the HTTP-to-RejectionsDB rejection audit helper."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI, Request

import llm_gateway_core.services.rejection_audit as rejection_audit_module
from llm_gateway_core.db.rejections_db import RejectionsDB
from llm_gateway_core.services.rejection_audit import record_request_rejection
from tests.runtime_test_support import bind_app_services


class RecordRequestRejectionTests(unittest.TestCase):
    @staticmethod
    def _request(app: FastAPI) -> Request:
        request = Request(
            {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "server": ("testserver", 80),
                "client": ("10.0.0.1", 1234),
                "scheme": "http",
                "method": "POST",
                "root_path": "",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "headers": [(b"x-title", b" tgBot ")],
                "app": app,
                "state": {},
            }
        )
        request.state.llmgateway_request_id = "req-abc"
        request.state.llmgateway_active_request_id = None
        request.state.api_key_id = 3
        request.state.gateway_auth_source = "bearer-virtual"
        return request

    def test_missing_services_raises_without_warning_fallback(self):
        app = FastAPI()
        legacy_db = MagicMock(spec=RejectionsDB)
        app.state.rejections_db = legacy_db
        request = self._request(app)

        with patch.object(rejection_audit_module.logger, "warning") as warning:
            with self.assertRaises(AttributeError):
                record_request_rejection(
                    request,
                    status_code=401,
                    reason="test",
                    category="auth_invalid",
                )

        warning.assert_not_called()
        legacy_db.insert_rejection.assert_not_called()

    def test_record_rejection_uses_container_db_and_preserves_payload(self):
        container_db = MagicMock(spec=RejectionsDB)
        legacy_db = MagicMock(spec=RejectionsDB)
        app = FastAPI()
        app.state.rejections_db = legacy_db
        bind_app_services(app, rejections_db=container_db)
        request = self._request(app)

        record_request_rejection(request, status_code=429, reason="rate limit", category="rate_limited")

        container_db.insert_rejection.assert_called_once_with(
            request_id="req-abc",
            api_key_id=3,
            path="/v1/chat/completions",
            method="POST",
            client_ip="10.0.0.1",
            status_code=429,
            category="rate_limited",
            reason="rate limit",
            auth_source="bearer-virtual",
            x_title="tgBot",
        )
        legacy_db.insert_rejection.assert_not_called()

    def test_record_rejection_swallows_container_insert_exception(self):
        container_db = MagicMock(spec=RejectionsDB)
        container_db.insert_rejection.side_effect = RuntimeError("db is down")
        legacy_db = MagicMock(spec=RejectionsDB)
        app = FastAPI()
        app.state.rejections_db = legacy_db
        bind_app_services(app, rejections_db=container_db)
        request = self._request(app)

        # Must not raise even though insert_rejection blows up — the caller's
        # error response must not be suppressed by audit failures.
        with self.assertLogs("llm_gateway_core.services.rejection_audit", level="ERROR") as log_ctx:
            record_request_rejection(
                request, status_code=403, reason="boom", category="unauthorized"
            )

        container_db.insert_rejection.assert_called_once()
        legacy_db.insert_rejection.assert_not_called()
        self.assertTrue(any("record_request_rejection" in msg for msg in log_ctx.output))
