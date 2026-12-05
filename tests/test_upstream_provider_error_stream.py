"""Coverage for the upstream-error stream probe (reasoning release and byte cap)."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.entrypoints import _attempt_model_fallback_rule
from llm_gateway_core.chat.streaming import detect_upstream_provider_error_stream
from llm_gateway_core.services.error_classifier import classify_error
from llm_gateway_core.services.request_handler import (
    LocalStreamObservationError,
    _stream_chunk_has_response_content,
)
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState
from tests._async_compat import run_async


def _sse(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def _delta(**delta) -> bytes:
    return _sse({"choices": [{"index": 0, "delta": delta}]})


def _response(*chunks: bytes, hang_after: bool = False) -> StreamingResponse:
    async def body():
        for chunk in chunks:
            yield chunk
        if hang_after:
            # Never set: the probe must not wait for the rest of the stream.
            await asyncio.Event().wait()

    return StreamingResponse(body(), media_type="text/event-stream")


async def _probe(response: StreamingResponse, max_buffered_bytes: object):
    return await detect_upstream_provider_error_stream(
        response,
        "provider-model",
        is_anthropic_provider=False,
        max_buffered_bytes=max_buffered_bytes,
    )


async def _read_all(response: StreamingResponse) -> bytes:
    parts = []
    async for chunk in response.body_iterator:
        parts.append(chunk)
    return b"".join(parts)


async def _read_first(response: StreamingResponse) -> bytes:
    iterator = response.body_iterator.__aiter__()
    return await iterator.__anext__()


class UpstreamProviderErrorStreamProbeTests(unittest.TestCase):
    def _assert_released_immediately(self, first_chunk: bytes) -> None:
        async def run():
            response, failure = await asyncio.wait_for(
                _probe(_response(first_chunk, hang_after=True), 1024),
                timeout=2,
            )
            self.assertIsNone(failure)
            self.assertEqual(await asyncio.wait_for(_read_first(response), timeout=2), first_chunk)

        run_async(run())

    def test_reasoning_field_releases_stream_immediately(self):
        self._assert_released_immediately(_delta(reasoning="think"))

    def test_reasoning_details_list_releases_stream(self):
        self._assert_released_immediately(
            _delta(reasoning_details=[{"type": "reasoning.text", "text": "x"}])
        )

    def test_reasoning_content_still_releases(self):
        self._assert_released_immediately(_delta(reasoning_content="think"))

    def test_empty_reasoning_details_does_not_release(self):
        chunks = (_delta(reasoning_details=[]), b"data: [DONE]\n\n")

        async def run():
            response, failure = await _probe(_response(*chunks), 1024)
            self.assertIsNone(failure)
            self.assertEqual(await _read_all(response), b"".join(chunks))

        run_async(run())

    def test_buffer_over_limit_fails_attempt_with_behavior_class(self):
        chunks = [_delta(role="assistant") for _ in range(10)]
        self.assertGreater(sum(len(chunk) for chunk in chunks), 256)
        source = _response(*chunks)

        async def run():
            return await _probe(source, 256)

        with self.assertLogs("llm_gateway_core.chat.streaming", level="WARNING") as captured:
            response, failure = run_async(run())

        self.assertIs(response, source)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.behavior_class, "stream_probe_overflow")
        self.assertEqual(classify_error(failure), "stream_probe_overflow")
        self.assertTrue(any("probe buffer exceeded 256 bytes" in line for line in captured.output))

    def test_error_prefix_text_over_limit_fails_attempt(self):
        chunks = (
            _delta(content="[Error] The upstream provider"),
            _delta(content=" failed " + "x" * 400),
        )

        async def run():
            return await _probe(_response(*chunks), 256)

        with self.assertLogs("llm_gateway_core.chat.streaming", level="WARNING"):
            _response_data, failure = run_async(run())

        self.assertEqual(failure.behavior_class, "stream_probe_overflow")

    def test_buffer_exactly_at_limit_is_allowed(self):
        role_chunk = _delta(role="assistant")
        done_chunk = b"data: [DONE]\n\n"
        limit = len(role_chunk) * 2 + len(done_chunk)
        chunks = (role_chunk, role_chunk, done_chunk)

        async def run():
            response, failure = await _probe(_response(*chunks), limit)
            self.assertIsNone(failure)
            self.assertEqual(await _read_all(response), b"".join(chunks))

        run_async(run())

    def test_upstream_error_text_still_detected_under_limit(self):
        chunk = _sse(
            {
                "choices": [{"delta": {"content": "[Error] The upstream provider"}}],
                "usage": {"completion_tokens": 14},
            }
        )

        async def run():
            return await _probe(_response(chunk), 1024 * 1024)

        _response_data, failure = run_async(run())

        self.assertEqual(failure.behavior_class, "upstream_provider_error")

    def test_invalid_limit_raises_local_stream_observation_error(self):
        for invalid in (None, 0, True):
            with self.subTest(limit=invalid):
                with self.assertRaises(LocalStreamObservationError) as caught:
                    run_async(_probe(_response(_delta(content="hi")), invalid))
                self.assertEqual(caught.exception.reason_code, "stream_event_limit_required")


def _attempt_stream(make_llm_request: AsyncMock, *, stream_event_max_bytes: int, retry_count: int = 0):
    provider = SimpleNamespace(
        baseUrl="https://provider.example",
        apikey="ONLY-KEY",
        models={},
        upstream_limits=None,
    )
    rule = {
        "provider": "provider",
        "model": "provider-model",
        "retry_count": retry_count,
        "use_provider_order_as_fallback": False,
    }
    request = SimpleNamespace(state=SimpleNamespace(), headers={})
    with patch("llm_gateway_core.chat.entrypoints.make_llm_request", new=make_llm_request):
        return run_async(
            _attempt_model_fallback_rule(
                request,
                Mock(),
                {"provider": provider},
                "gateway-model",
                {
                    "model": "gateway-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
                rule,
                True,
                proxy_http_clients={},
                upstream_routing_state=UpstreamRoutingState(),
                stream_event_max_bytes=stream_event_max_bytes,
            )
        )


class UpstreamProviderErrorStreamDispatchTests(unittest.TestCase):
    def test_dispatch_passes_stream_event_max_bytes_to_probe(self):
        make_llm_request = AsyncMock(
            return_value=(_response(_delta(content="hi"), b"data: [DONE]\n\n"), None)
        )
        probe = AsyncMock(side_effect=lambda response, *_args, **_kwargs: (response, None))

        with patch(
            "llm_gateway_core.chat.attempt.detect_upstream_provider_error_stream",
            new=probe,
        ):
            _response_data, error_detail, _attempt_number = _attempt_stream(
                make_llm_request,
                stream_event_max_bytes=1024 * 1024,
            )

        self.assertIsNone(error_detail)
        probe.assert_awaited_once()
        self.assertEqual(probe.await_args.kwargs["max_buffered_bytes"], 1024 * 1024)

    def test_overflow_fails_attempt_without_local_retry(self):
        chunks = [_delta(role="assistant") for _ in range(10)]
        make_llm_request = AsyncMock(return_value=(_response(*chunks), None))

        with self.assertLogs(level="WARNING") as captured:
            response_data, error_detail, _attempt_number = _attempt_stream(
                make_llm_request,
                stream_event_max_bytes=256,
                retry_count=2,
            )

        self.assertIsNone(response_data)
        self.assertIn("probe buffer limit", error_detail)
        self.assertTrue(
            any(
                "(stream_probe_overflow)" in line and "skipping local retry" in line
                for line in captured.output
            )
        )
        self.assertFalse(
            any("Detected upstream-provider error response" in line for line in captured.output)
        )
        make_llm_request.assert_awaited_once()


class StreamChunkHasResponseContentTests(unittest.TestCase):
    def test_stream_chunk_has_response_content_counts_reasoning_details(self):
        self.assertTrue(
            _stream_chunk_has_response_content(
                {"choices": [{"delta": {"reasoning_details": [{"type": "reasoning.text"}]}}]}
            )
        )
        self.assertFalse(
            _stream_chunk_has_response_content({"choices": [{"delta": {"reasoning_details": []}}]})
        )


if __name__ == "__main__":
    unittest.main()
