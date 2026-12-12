import json
import logging
import time
import unittest
from collections.abc import AsyncIterator
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import anyio
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

import main
from llm_gateway_core.chat import entrypoints as chat_entrypoints
from llm_gateway_core.chat.accounting import _EMPTY_HANDOFF, ChatTerminalHandoff
from llm_gateway_core.services import response_schema_validation
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState
from llm_gateway_core.utils.usage_tracking import ModelCostRates
from tests._async_compat import run_async
from tests.chat_accounting_test_support import install_main_chat_accounting_double
from tests.test_chat_accounting_integration import (
    _direct_request,
    _owned_test_stream,
    _provider_config,
)


SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}


def _schema_request(*, stream: bool = False, schema: object = SCHEMA) -> dict:
    return {
        "model": "gateway-model",
        "messages": [{"role": "user", "content": "Weather?"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "w", "schema": schema}},
        "stream": stream,
    }


def _completion(content: str) -> dict:
    return {
        "id": "c1",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }


def _stream_response(content: str) -> StreamingResponse:
    async def body() -> AsyncIterator[bytes]:
        yield (
            b'data: {"id":"s1","choices":[{"index":0,"delta":{"role":"assistant","content":'
            + json.dumps(content).encode()
            + b"}}]}\n\n"
        )
        yield b'data: {"id":"s1","choices":[{"index":0,"finish_reason":"stop","delta":{}}]}\n\n'
        yield b"data: [DONE]\n\n"

    return StreamingResponse(body(), media_type="text/event-stream")


class ResponseSchemaDispatchTests(unittest.TestCase):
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

    def _config_loader(self, *, validate: bool, context_overflow: bool = False) -> Mock:
        loader = Mock()
        loader.providers_config = {
            "first-provider": SimpleNamespace(baseUrl="https://first.example", apikey="DIRECT-KEY"),
            "second-provider": SimpleNamespace(baseUrl="https://second.example", apikey="DIRECT-KEY"),
        }
        rule = {
            "fallback_models": [
                {"provider": "first-provider", "model": "first-model", "use_provider_order_as_fallback": False},
            ],
            "rotate_models": False,
            "validate_response_schema": validate,
        }
        second = {"provider": "second-provider", "model": "second-model", "use_provider_order_as_fallback": False}
        if context_overflow:
            rule["context_overflow_fallback"] = second
        else:
            rule["fallback_models"].append(second)
        loader.fallback_rules = {"gateway-model": rule}
        loader.load_providers.return_value = loader.providers_config
        loader.load_fallback_rules.return_value = loader.fallback_rules
        loader.load_complete.return_value = loader
        return loader

    def _post(self, config_loader_cls, async_client_ctor, loader, payload) -> tuple[int, object]:
        config_loader_cls.return_value = loader
        fake_http_client = Mock()
        fake_http_client.aclose = AsyncMock()
        async_client_ctor.return_value = fake_http_client
        with patch.object(main.settings, "gateway_api_key", "test-gateway-key"):
            with TestClient(main.app) as client:
                if payload.get("stream"):
                    with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        json=payload,
                        headers={"Authorization": "Bearer test-gateway-key"},
                    ) as response:
                        return response.status_code, response.read().decode("utf-8")
                response = client.post(
                    "/v1/chat/completions",
                    json=payload,
                    headers={"Authorization": "Bearer test-gateway-key"},
                )
                return response.status_code, response.json()

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_mismatch_fails_over_to_next_model(self, config_loader_cls, async_client_ctor, _db, make_llm_request_mock):
        make_llm_request_mock.side_effect = [
            (_completion('{"town": "Paris"}'), None),
            (_completion('{"city": "Paris"}'), None),
        ]
        status, body = self._post(config_loader_cls, async_client_ctor, self._config_loader(validate=True), _schema_request())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body["choices"][0]["message"]["content"]), {"city": "Paris"})
        self.assertEqual(make_llm_request_mock.await_count, 2)

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_all_models_mismatch_returns_503_with_reason(
        self, config_loader_cls, async_client_ctor, _db, make_llm_request_mock
    ):
        make_llm_request_mock.side_effect = [
            (_completion('{"town": "Paris"}'), None),
            (_completion('{"town": "Rome"}'), None),
        ]
        status, body = self._post(config_loader_cls, async_client_ctor, self._config_loader(validate=True), _schema_request())
        self.assertEqual(status, 503)
        self.assertEqual([entry["error_class"] for entry in body["attempts"]], ["schema_mismatch", "schema_mismatch"])
        self.assertIn("does not match JSON schema", json.dumps(body))

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_flag_disabled_returns_mismatching_answer(self, config_loader_cls, async_client_ctor, _db, make_llm_request_mock):
        make_llm_request_mock.return_value = (_completion('{"town": "Paris"}'), None)
        status, body = self._post(config_loader_cls, async_client_ctor, self._config_loader(validate=False), _schema_request())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body["choices"][0]["message"]["content"]), {"town": "Paris"})
        self.assertEqual(make_llm_request_mock.await_count, 1)

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_invalid_schema_returns_400_without_upstream_call(
        self, config_loader_cls, async_client_ctor, _db, make_llm_request_mock
    ):
        status, body = self._post(
            config_loader_cls,
            async_client_ctor,
            self._config_loader(validate=True),
            _schema_request(schema={"type": "no-such-type"}),
        )
        self.assertEqual(status, 400)
        self.assertIn("Invalid response_format JSON schema", json.dumps(body))
        make_llm_request_mock.assert_not_awaited()

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_stream_mismatch_never_reaches_client_and_switches_model(
        self, config_loader_cls, async_client_ctor, _db, make_llm_request_mock
    ):
        make_llm_request_mock.side_effect = [
            (_stream_response('{"town": "Paris"}'), None),
            (_stream_response('{"city": "Rome"}'), None),
        ]
        status, text = self._post(
            config_loader_cls, async_client_ctor, self._config_loader(validate=True), _schema_request(stream=True)
        )
        self.assertEqual(status, 200)
        self.assertNotIn("town", text)
        self.assertIn("Rome", text)
        self.assertIn("data: [DONE]", text)
        self.assertEqual(make_llm_request_mock.await_count, 2)

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_stream_over_buffer_limit_switches_model(
        self, config_loader_cls, async_client_ctor, _db, make_llm_request_mock
    ):
        make_llm_request_mock.side_effect = [
            (_stream_response('{"city": "' + "x" * 400 + '"}'), None),
            (_stream_response('{"city": "Rome"}'), None),
        ]
        with patch.object(response_schema_validation, "RESPONSE_SCHEMA_STREAM_MAX_BYTES", 300), patch(
            "llm_gateway_core.chat.attempt.RESPONSE_SCHEMA_STREAM_MAX_BYTES", 300
        ), self.assertLogs(level=logging.WARNING) as logs:
            status, text = self._post(
                config_loader_cls, async_client_ctor, self._config_loader(validate=True), _schema_request(stream=True)
            )
        self.assertEqual(status, 200)
        self.assertNotIn("xxxx", text)
        self.assertIn("Rome", text)
        self.assertTrue(
            any("Response schema validation failed (stream_probe_overflow)" in line for line in logs.output),
            logs.output,
        )

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_unresolvable_ref_returns_400_without_upstream_call(
        self, config_loader_cls, async_client_ctor, _db, make_llm_request_mock
    ):
        status, body = self._post(
            config_loader_cls,
            async_client_ctor,
            self._config_loader(validate=True),
            _schema_request(schema={"type": "object", "properties": {"city": {"$ref": "#/$defs/missing"}}}),
        )
        self.assertEqual(status, 400)
        self.assertIn("unresolvable reference", json.dumps(body))
        make_llm_request_mock.assert_not_awaited()

    @patch("llm_gateway_core.chat.entrypoints.make_llm_request")
    @patch("main.TokensUsageDB")
    @patch("llm_gateway_core.services.http_client_factory.httpx.AsyncClient")
    @patch("main.ConfigLoader")
    def test_context_overflow_fallback_is_validated_too(
        self, config_loader_cls, async_client_ctor, _db, make_llm_request_mock
    ):
        make_llm_request_mock.side_effect = [
            (None, "This model's maximum context length is 8192 tokens"),
            (_completion('{"town": "Paris"}'), None),
        ]
        status, body = self._post(
            config_loader_cls,
            async_client_ctor,
            self._config_loader(validate=True, context_overflow=True),
            _schema_request(),
        )
        self.assertEqual(status, 503)
        self.assertEqual(body["attempts"][-1]["error_class"], "schema_mismatch")


async def _attempt(
    response_data: object, *, streaming: bool, validate: bool = True, schema: object = SCHEMA, events_db=None,
    use_handoff: bool = True
) -> tuple[object, object, ChatTerminalHandoff]:
    handoff = ChatTerminalHandoff()
    auth_material = SimpleNamespace(headers={"Authorization": "Bearer upstream-secret"}, upstream_key_fingerprint=None)
    with (
        patch.object(chat_entrypoints, "resolve_provider_auth_material", new=AsyncMock(return_value=auth_material)),
        patch.object(chat_entrypoints, "make_llm_request", new=AsyncMock(return_value=(response_data, None))),
    ):
        result, error, _attempt_number = await chat_entrypoints._attempt_model_fallback_rule(
            _direct_request(),
            object(),
            {"provider-a": _provider_config()},
            "gateway-model",
            {**_schema_request(stream=streaming, schema=schema), "model": "gateway-model"},
            {"provider": "provider-a", "model": "model-a", "validate_response_schema": validate},
            streaming,
            proxy_http_clients={},
            upstream_routing_state=UpstreamRoutingState(),
            chat_accounting_handoff=handoff if use_handoff else None,
            cost_rate_registry={("provider-a", "model-a"): ModelCostRates(1.0, 2.0)},
            stream_event_max_bytes=1024 * 1024,
            fallback_events_db=events_db,
            request_id="request-1",
        )
    return result, error, handoff


def _has_published(handoff: ChatTerminalHandoff) -> bool:
    return handoff._stream_observer is not None or handoff._observation is not _EMPTY_HANDOFF  # noqa: SLF001


class ResponseSchemaAccountingHandoffTests(unittest.TestCase):
    def test_rejected_non_stream_attempt_does_not_publish(self):
        _result, error, handoff = run_async(_attempt(_completion('{"town": "Paris"}'), streaming=False))
        self.assertIn("does not match JSON schema", str(error))
        self.assertFalse(_has_published(handoff))

    def test_rejected_stream_attempt_does_not_publish(self):
        async def body() -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"index":0,"delta":{"content":"{\\"town\\": 1}"}}]}\n\n'
            yield b"data: [DONE]\n\n"

        _result, error, handoff = run_async(_attempt(_owned_test_stream(body()), streaming=True))
        self.assertIn("does not match JSON schema", str(error))
        self.assertFalse(_has_published(handoff))

    def test_valid_stream_keeps_ttft_and_publishes(self):
        async def body() -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"index":0,"delta":{"content":"{\\"city\\": \\"Rome\\"}"}}]}\n\n'
            yield b"data: [DONE]\n\n"

        upstream = _owned_test_stream(body())
        upstream.llmgateway_ttft_ms = 42
        upstream.llmgateway_upstream_usage = {"prompt_tokens": 1}
        result, error, handoff = run_async(_attempt(upstream, streaming=True))
        self.assertIsNone(error)
        self.assertEqual(result.llmgateway_ttft_ms, 42)
        self.assertEqual(result.llmgateway_upstream_usage, {"prompt_tokens": 1})
        self.assertIsNotNone(handoff._stream_observer)  # noqa: SLF001


class ResponseSchemaAttemptTests(unittest.TestCase):
    def test_rejected_non_stream_attempt_records_rejected_component(self):
        events_db = Mock()
        with patch.object(ChatTerminalHandoff, "record_rejected_component") as record:
            _result, error, _handoff = run_async(_attempt(_completion('{"town": "Paris"}'), streaming=False, events_db=events_db))
        self.assertIn("does not match JSON schema", str(error))
        record.assert_called_once()
        self.assertEqual(events_db.insert_event.call_args.kwargs["cost_usd"], record.call_args.args[0].usage.cost)

    def test_rejected_response_records_cost_without_handoff(self):
        events_db = Mock()
        response = _completion('{"town": "Paris"}')
        response["usage"]["cost"] = 0
        _result, error, _handoff = run_async(_attempt(
            response, streaming=False, events_db=events_db, use_handoff=False,
        ))
        self.assertIsNotNone(error)
        self.assertEqual(events_db.insert_event.call_args.kwargs["cost_usd"], 0)

    def test_rejected_stream_records_usage_without_upstream_cost(self):
        async def body() -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"index":0,"delta":{"content":"{\\"town\\": 1}"}}]}\n\n'
            yield b"data: [DONE]\n\n"

        upstream = _owned_test_stream(body())
        upstream.llmgateway_upstream_usage = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
        events_db = Mock()
        with patch.object(ChatTerminalHandoff, "record_rejected_component") as record:
            _result, error, _handoff = run_async(_attempt(upstream, streaming=True, events_db=events_db))
        self.assertIn("does not match JSON schema", str(error))
        record.assert_called_once()
        component = record.call_args.args[0]
        self.assertGreater(component.usage.cost, 0)
        self.assertEqual(events_db.insert_event.call_args.kwargs["cost_usd"], component.usage.cost)

    def test_schema_error_after_provider_answer_is_still_accounted(self):
        def broken_validation(*_args):
            raise response_schema_validation.InvalidResponseSchemaError("unresolvable reference: #/nowhere")

        with (
            patch("llm_gateway_core.chat.attempt.validate_response_text", new=broken_validation),
            patch.object(ChatTerminalHandoff, "record_rejected_component") as record,
        ):
            with self.assertRaises(response_schema_validation.InvalidResponseSchemaError):
                run_async(_attempt(_completion('{"city": "Paris"}'), streaming=False))
        record.assert_called_once()

    def test_rejected_stream_without_done_skips_usage_without_cost(self):
        async def body() -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"index":0,"delta":{"content":"{\\"town\\": 1}"}}]}\n\n'

        upstream = _owned_test_stream(body())
        upstream.llmgateway_upstream_usage = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
        with patch.object(ChatTerminalHandoff, "record_rejected_component") as record:
            _result, error, _handoff = run_async(_attempt(upstream, streaming=True))
        self.assertIsNotNone(error)
        record.assert_not_called()

    def test_catastrophic_pattern_does_not_stall_event_loop(self):
        schema = {"type": "object", "properties": {"a": {"type": "string", "pattern": "^(a|aa)+$"}}}
        ticks: list[float] = []

        async def scenario() -> tuple[object, float]:
            started = time.monotonic()
            result: dict[str, object] = {}

            async def ticker() -> None:
                while "error" not in result:
                    ticks.append(time.monotonic())
                    await anyio.sleep(0.01)

            async def run_attempt() -> None:
                _response, error, _handoff = await _attempt(
                    _completion(json.dumps({"a": "a" * 40 + "!"})), streaming=False, schema=schema
                )
                result["error"] = error

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(ticker)
                task_group.start_soon(run_attempt)
            return result["error"], time.monotonic() - started

        # A longer budget makes a GIL-holding match show up as one big gap,
        # far above the scheduling noise of the attempt itself.
        with (
            patch.object(response_schema_validation, "RESPONSE_SCHEMA_REGEX_TIMEOUT_SECONDS", 2.0),
            patch.object(response_schema_validation, "RESPONSE_SCHEMA_REGEX_BUDGET_SECONDS", 2.0),
        ):
            error, elapsed = run_async(scenario())
        self.assertIn("timed out", str(error))
        self.assertLess(elapsed, 4.0)
        gaps = [later - earlier for earlier, later in zip(ticks, ticks[1:])]
        self.assertGreater(len(gaps), 10)
        self.assertLess(max(gaps), 1.0)

    def test_stream_without_flag_is_not_buffered(self):
        state = {"finished": False}

        async def body() -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"index":0,"delta":{"content":"first"}}]}\n\n'
            yield b'data: {"choices":[{"index":0,"delta":{"content":" second"}}]}\n\n'
            yield b"data: [DONE]\n\n"
            state["finished"] = True

        async def scenario() -> bytes:
            result, error, _handoff = await _attempt(_owned_test_stream(body()), streaming=True, validate=False)
            self.assertIsNone(error)
            first_chunk = await result.body_iterator.__anext__()
            finished_after_first_chunk = state["finished"]
            await result.body_iterator.aclose()
            self.assertFalse(finished_after_first_chunk)
            return first_chunk if isinstance(first_chunk, bytes) else first_chunk.encode()

        self.assertIn(b"first", run_async(scenario()))


if __name__ == "__main__":
    unittest.main()
