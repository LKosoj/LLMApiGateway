import io
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastapi import HTTPException

from tests._async_compat import run_async
from llm_gateway_core.api.v1.operation_proxy import (
    DownstreamHTTPException,
    extract_downstream_error_detail,
    proxy_json_raw_to_downstream,
    proxy_json_to_downstream,
    proxy_multipart_raw_to_downstream,
    proxy_multipart_to_downstream,
    sanitize_target_url_for_log,
)


class _FakeDownstreamResponse:
    def __init__(self, status_code: int, text: str):
        self.status_code = status_code
        self.text = text
        self.content = text.encode("utf-8")
        self.headers = {"content-type": "application/json"}

    def json(self):
        return {"error": self.text}


@pytest.mark.parametrize(
    ('failure', 'attempts'),
    [(httpx.ReadTimeout, 1), (httpx.WriteTimeout, 1), (httpx.ConnectTimeout, 4), (httpx.ConnectError, 4)],
)
def test_multipart_connect_only_retries(failure, attempts):
    client = Mock(spec=httpx.AsyncClient)
    client.post = AsyncMock(side_effect=failure('failure'))
    with pytest.raises(HTTPException):
        run_async(proxy_multipart_to_downstream(
            'https://provider.example/jobs', {}, {}, [], client, retry_count=3, retry_connect_only=True,
        ))
    assert client.post.await_count == attempts


def test_multipart_connect_only_does_not_retry_http_error():
    client = Mock(spec=httpx.AsyncClient)
    client.post = AsyncMock(return_value=_FakeDownstreamResponse(503, 'failure'))
    with pytest.raises(HTTPException):
        run_async(proxy_multipart_to_downstream(
            'https://provider.example/jobs', {}, {}, [], client, retry_count=3, retry_connect_only=True,
        ))
    assert client.post.await_count == 1


class OperationProxyErrorDisclosureTests(unittest.TestCase):
    def test_downstream_http_error_detail_includes_body_and_redacts_secrets(self):
        response = httpx.Response(
            500,
            text='{"error":"quota exceeded","auth":"Bearer super-secret-token","key":"sk-live123456"}',
            request=httpx.Request("POST", "https://provider.example/v1/run"),
        )

        detail = extract_downstream_error_detail(response)

        self.assertIn("Downstream request failed with status 500:", detail)
        self.assertIn("quota exceeded", detail)
        self.assertNotIn("super-secret-token", detail)
        self.assertNotIn("sk-live123456", detail)

    def test_downstream_http_error_empty_body_uses_status_only(self):
        response = httpx.Response(
            502,
            text="   ",
            request=httpx.Request("POST", "https://provider.example/v1/run"),
        )

        detail = extract_downstream_error_detail(response)

        self.assertEqual(detail, "Downstream request failed with status 502.")

    def test_downstream_http_error_body_is_logged_with_secrets_redacted(self):
        response = httpx.Response(
            503,
            text='{"error":"enterprise quota exceeds range","token":"Bearer secret-token-123"}',
            request=httpx.Request("POST", "https://provider.example/v1/run"),
        )

        with patch("llm_gateway_core.api.v1.operation_proxy.logger.warning") as warning_mock:
            extract_downstream_error_detail(response)

        logged = " ".join(str(arg) for call in warning_mock.call_args_list for arg in call.args)
        self.assertIn("enterprise quota exceeds range", logged)
        self.assertNotIn("secret-token-123", logged)

    def test_sanitized_target_url_for_log_drops_query_and_fragment(self):
        sanitized = sanitize_target_url_for_log("https://provider.example/v1/run?token=SECRET_TOKEN#SECRET")

        self.assertEqual(sanitized, "https://provider.example/v1/run")
        self.assertNotIn("SECRET_TOKEN", sanitized)

    def test_json_proxy_http_error_detail_includes_body_and_redacts_secrets(self):
        http_client = Mock(spec=httpx.AsyncClient)
        http_client.post = AsyncMock(
            return_value=_FakeDownstreamResponse(500, "upstream error with Bearer top-secret-val")
        )

        with self.assertRaises(HTTPException) as exc_info:
            run_async(
                proxy_json_to_downstream(
                    "https://provider.example/v1/run",
                    {"Authorization": "Bearer secret"},
                    {"input": "hello"},
                    http_client,
                )
            )

        self.assertEqual(exc_info.exception.status_code, 503)
        self.assertEqual(
            exc_info.exception.detail,
            "Downstream request failed with status 500: upstream error with Bearer [redacted]",
        )
        self.assertNotIn("top-secret-val", str(exc_info.exception.detail))

    def test_raw_json_proxy_http_error_detail_includes_body_and_redacts_secrets(self):
        http_client = Mock(spec=httpx.AsyncClient)
        http_client.post = AsyncMock(
            return_value=_FakeDownstreamResponse(400, "invalid param api_key=sk-secret999")
        )

        with self.assertRaises(HTTPException) as exc_info:
            run_async(
                proxy_json_raw_to_downstream(
                    "https://provider.example/v1/run",
                    {"Authorization": "Bearer secret"},
                    {"input": "hello"},
                    http_client,
                )
            )

        self.assertEqual(exc_info.exception.status_code, 400)
        self.assertIn("Downstream request failed with status 400: invalid param", exc_info.exception.detail)
        self.assertNotIn("sk-secret999", str(exc_info.exception.detail))

    def test_network_errors_use_generic_client_detail(self):
        request = httpx.Request("POST", "https://provider.example/v1/run?token=SECRET_TOKEN")

        cases = (
            (
                "json",
                lambda client: proxy_json_to_downstream(
                    "https://provider.example/v1/run?token=SECRET_TOKEN",
                    {"Authorization": "Bearer secret"},
                    {"input": "hello"},
                    client,
                ),
            ),
            (
                "raw_json",
                lambda client: proxy_json_raw_to_downstream(
                    "https://provider.example/v1/run?token=SECRET_TOKEN",
                    {"Authorization": "Bearer secret"},
                    {"input": "hello"},
                    client,
                ),
            ),
            (
                "multipart",
                lambda client: proxy_multipart_to_downstream(
                    "https://provider.example/v1/run?token=SECRET_TOKEN",
                    {"Authorization": "Bearer secret"},
                    {"field": "value"},
                    [],
                    client,
                ),
            ),
            (
                "raw_multipart",
                lambda client: proxy_multipart_raw_to_downstream(
                    "https://provider.example/v1/run?token=SECRET_TOKEN",
                    {"Authorization": "Bearer secret"},
                    {"field": "value"},
                    [],
                    client,
                ),
            ),
        )

        for name, call_proxy in cases:
            with self.subTest(name=name):
                http_client = Mock(spec=httpx.AsyncClient)
                http_client.post = AsyncMock(
                    side_effect=httpx.ConnectError("provider failed with SECRET_TOKEN", request=request)
                )

                with self.assertRaises(HTTPException) as exc_info:
                    run_async(call_proxy(http_client))

                self.assertEqual(exc_info.exception.status_code, 503)
                self.assertEqual(exc_info.exception.detail, "Downstream request failed.")
                self.assertNotIn("SECRET_TOKEN", str(exc_info.exception.detail))

    def test_network_error_log_does_not_echo_raw_exception_text_or_url_query(self):
        request = httpx.Request("POST", "https://provider.example/v1/run?token=SECRET_TOKEN")
        http_client = Mock(spec=httpx.AsyncClient)
        http_client.post = AsyncMock(
            side_effect=httpx.ConnectError("provider failed with SECRET_TOKEN", request=request)
        )

        with patch("llm_gateway_core.api.v1.operation_proxy.logger.warning") as warning_mock:
            with self.assertRaises(HTTPException):
                run_async(
                    proxy_json_to_downstream(
                        "https://provider.example/v1/run?token=SECRET_TOKEN",
                        {"Authorization": "Bearer secret"},
                        {"input": "hello"},
                        http_client,
                    )
                )

        logged = " ".join(str(arg) for call in warning_mock.call_args_list for arg in call.args)
        self.assertNotIn("SECRET_TOKEN", logged)
        self.assertTrue(warning_mock.call_args_list)
        self.assertTrue(all(call.kwargs.get("exc_info") is not True for call in warning_mock.call_args_list))

    def test_multipart_proxies_rewind_file_payload_before_every_attempt(self):
        proxy_cases = (
            ("multipart", proxy_multipart_to_downstream),
            ("raw_multipart", proxy_multipart_raw_to_downstream),
        )

        for name, proxy in proxy_cases:
            with self.subTest(name=name):
                upload = io.BytesIO(b"complete upload")
                upload.seek(0, io.SEEK_END)
                files = [
                    ("file", ("upload.bin", upload, "application/octet-stream")),
                    ("inline", ("inline.bin", b"inline bytes", "application/octet-stream")),
                ]
                uploaded_contents: list[list[bytes]] = []
                http_client = Mock(spec=httpx.AsyncClient)

                async def post(*_args, **kwargs):
                    attempt_contents = []
                    for _, (_, content, _) in kwargs["files"]:
                        attempt_contents.append(content if isinstance(content, bytes) else content.read())
                    uploaded_contents.append(attempt_contents)  # noqa: B023  # closure is used only in this iteration
                    status_code = 500 if len(uploaded_contents) == 1 else 200  # noqa: B023  # closure is used only in this iteration
                    return _FakeDownstreamResponse(status_code, "ok")

                http_client.post = AsyncMock(side_effect=post)

                run_async(
                    proxy(
                        "https://provider.example/v1/run",
                        {"Authorization": "Bearer secret"},
                        {"field": "value"},
                        files,
                        http_client,
                        retry_count=1,
                    )
                )

                self.assertEqual(
                    uploaded_contents,
                    [
                        [b"complete upload", b"inline bytes"],
                        [b"complete upload", b"inline bytes"],
                    ],
                )
                self.assertEqual(http_client.post.await_count, 2)

    def test_multipart_rewind_failure_is_local_and_credential_safe(self):
        class BrokenFile:
            def seek(self, _offset):
                raise OSError("SECRET_CREDENTIAL")

        proxy_cases = (
            ("multipart", proxy_multipart_to_downstream),
            ("raw_multipart", proxy_multipart_raw_to_downstream),
        )

        for name, proxy in proxy_cases:
            with self.subTest(name=name):
                http_client = Mock(spec=httpx.AsyncClient)
                http_client.post = AsyncMock()

                with self.assertRaises(HTTPException) as exc_info:
                    run_async(
                        proxy(
                            "https://provider.example/v1/run",
                            {"Authorization": "Bearer secret"},
                            {"field": "value"},
                            [("file", ("upload.bin", BrokenFile(), "application/octet-stream"))],
                            http_client,
                            retry_count=2,
                        )
                    )

                self.assertEqual(exc_info.exception.status_code, 500)
                self.assertEqual(
                    exc_info.exception.detail,
                    "Unable to prepare uploaded file for downstream request.",
                )
                self.assertNotIn("SECRET_CREDENTIAL", str(exc_info.exception.detail))
                http_client.post.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422, 429, 500, 502, 503])
@pytest.mark.parametrize("transport", ["json", "stream", "raw_json", "multipart", "raw_multipart"])
def test_provider_http_errors_are_distinct_from_local_errors(status, transport):
    async def scenario():
        calls = []

        async def upstream(request):
            calls.append(request)
            return httpx.Response(status, json={"error": "upstream failure"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            target = "https://provider.example/run"
            with pytest.raises(DownstreamHTTPException) as exc_info:
                if transport in ("json", "stream"):
                    await proxy_json_to_downstream(
                        target, {}, {"stream": transport == "stream"}, client,
                    )
                elif transport == "raw_json":
                    await proxy_json_raw_to_downstream(target, {}, {}, client)
                elif transport == "multipart":
                    await proxy_multipart_to_downstream(target, {}, {}, [], client)
                else:
                    await proxy_multipart_raw_to_downstream(target, {}, {}, [], client)
            assert exc_info.value.status_code == (503 if status == 429 or status >= 500 else status)
            assert len(calls) == 1

    run_async(scenario())
