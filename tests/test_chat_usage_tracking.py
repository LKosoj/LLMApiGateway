import unittest
from contextlib import ExitStack, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from llm_gateway_core.chat import dispatch as chat_dispatch
from llm_gateway_core.chat import stream_observer
from llm_gateway_core.middleware import chat_logging
from llm_gateway_core.middleware.response_observation import (
    ResponseObservationMiddleware,
)
from llm_gateway_core.middleware.runtime_snapshot import RuntimeSnapshotMiddleware
from llm_gateway_core.utils.usage_tracking import ModelCostRates
from tests.chat_accounting_test_support import install_legacy_chat_logging_passthrough
from tests.runtime_test_support import bind_app_services, installed_runtime


def _install_chat_logging(
    app: FastAPI,
    *,
    tokens_usage_db,
    cost_rate_registry=None,
) -> None:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with installed_runtime(
            _app,
            tokens_usage_db=tokens_usage_db,
            snapshot_overrides={
                "cost_rate_registry": dict(cost_rate_registry or {}),
            },
        ):
            yield

    app.router.lifespan_context = lifespan
    app.add_middleware(
        ResponseObservationMiddleware,
        request_preparer=chat_logging.prepare_chat_response_observation,
    )
    app.add_middleware(RuntimeSnapshotMiddleware)


class ChatUsageTrackingTests(unittest.TestCase):
    def setUp(self):
        self._accounting_stack = ExitStack()
        self.addCleanup(self._accounting_stack.close)
        install_legacy_chat_logging_passthrough(self._accounting_stack)
        self._fake_db = Mock()

    def test_usage_stats_record_incoming_x_title_header(self):
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "provider-name"
            request.state.llmgateway_provider_model = "provider-model"
            return JSONResponse(
                content={
                    "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                    },
                    "model": "provider-model",
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(
                stream_observer,
                "record_chat_observability",
                wraps=stream_observer.record_chat_observability,
            ) as observability_mock:
                with TestClient(app) as client:
                    response = client.post(
                        "/v1/chat/completions",
                        json={"model": "demo-model"},
                        headers={"X-Title": " tgBot "},
                    )

        self.assertEqual(response.status_code, 200)
        observability_mock.assert_called_once()
        call_args = dict(observability_mock.call_args.args[3])
        self.assertEqual(call_args["x_title"], "tgBot")

    def test_chat_logging_uses_typed_runtime_services(self):
        app = FastAPI()
        typed_db = Mock()
        _install_chat_logging(app, tokens_usage_db=typed_db)

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "provider-name"
            request.state.llmgateway_provider_model = "provider-model"
            return JSONResponse(
                content={
                    "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                    },
                    "model": "provider-model",
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(
                stream_observer,
                "record_chat_observability",
                wraps=stream_observer.record_chat_observability,
            ) as observability_mock:
                with TestClient(app) as client:
                    response = client.post("/v1/chat/completions", json={"model": "demo-model"})

        self.assertEqual(response.status_code, 200)
        observability_mock.assert_called_once()
        self.assertIs(
            observability_mock.call_args.kwargs["services"].tokens_usage_db,
            typed_db,
        )
        typed_db.insert_usage.assert_not_called()
        self._fake_db.insert_usage.assert_not_called()

    def test_chat_logging_keeps_two_app_instances_isolated(self):
        first_app = FastAPI()
        first_db = Mock()
        _install_chat_logging(first_app, tokens_usage_db=first_db)

        second_app = FastAPI()
        second_db = Mock()
        _install_chat_logging(second_app, tokens_usage_db=second_db)

        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "provider-name"
            request.state.llmgateway_provider_model = "provider-model"
            return JSONResponse(
                content={
                    "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
                    "model": "provider-model",
                }
            )

        first_app.post("/v1/chat/completions")(completions)
        second_app.post("/v1/chat/completions")(completions)

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(
                stream_observer,
                "record_chat_observability",
                wraps=stream_observer.record_chat_observability,
            ) as observability_mock:
                with TestClient(first_app) as first_client:
                    first_response = first_client.post("/v1/chat/completions", json={"model": "first-model"})
                with TestClient(second_app) as second_client:
                    second_response = second_client.post("/v1/chat/completions", json={"model": "second-model"})

        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(second_response.status_code, 200)
        self.assertEqual(observability_mock.call_count, 2)
        self.assertEqual(
            observability_mock.call_args_list[0].args[3]["gateway_model"],
            "first-model",
        )
        self.assertEqual(
            observability_mock.call_args_list[1].args[3]["gateway_model"],
            "second-model",
        )
        self.assertIs(
            observability_mock.call_args_list[0].kwargs["services"].tokens_usage_db,
            first_db,
        )
        self.assertIs(
            observability_mock.call_args_list[1].kwargs["services"].tokens_usage_db,
            second_db,
        )
        first_db.insert_usage.assert_not_called()
        second_db.insert_usage.assert_not_called()
        self._fake_db.insert_usage.assert_not_called()

    def test_model_rotation_db_uses_typed_services_identity(self):
        app = FastAPI()
        typed_db = Mock()
        legacy_db = Mock()
        bind_app_services(app, model_rotation_db=typed_db)
        app.state.model_rotation_db = legacy_db
        request = SimpleNamespace(app=app)

        self.assertIs(chat_dispatch._require_model_rotation_db(request), typed_db)
        self.assertIsNot(chat_dispatch._require_model_rotation_db(request), legacy_db)

    def test_model_rotation_db_fails_closed_without_services(self):
        request = SimpleNamespace(app=FastAPI())

        with self.assertRaises(AttributeError):
            chat_dispatch._require_model_rotation_db(request)

    def test_usage_stats_are_recorded_even_when_file_logging_is_disabled(self):
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "provider-name"
            request.state.llmgateway_provider_model = "provider-model"
            return JSONResponse(
                content={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "hello",
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                        "cost": 0.001,
                    },
                    "model": "provider-model",
                    "request_id": "req-123",
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post("/v1/chat/completions", json={"model": "demo-model"})

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = dict(observability_mock.call_args.args[3])
        self.assertGreaterEqual(call_args.pop("duration_ms"), 0)
        call_args.pop("_upstream_cost_present")
        self.assertEqual(
            call_args,
            {
                "x_title": "testclient",
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "total_tokens": 7,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "cost": 0.001,
                "gateway_model": "demo-model",
                "operation": "chat",
                "provider": "provider-name",
                "request_id": "req-123",
                "model": "provider-model",
            },
        )

    def test_usage_stats_prefer_actual_gateway_provider_model_over_short_response_model(self):
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "devbox"
            request.state.llmgateway_provider_model = "zai.glm-5"
            return JSONResponse(
                content={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "hello",
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                        "cost": 0.001,
                    },
                    "model": "glm-5",
                    "request_id": "req-789",
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post("/v1/chat/completions", json={"model": "demo-model"})

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = dict(observability_mock.call_args.args[3])
        self.assertGreaterEqual(call_args.pop("duration_ms"), 0)
        call_args.pop("_upstream_cost_present")
        self.assertEqual(
            call_args,
            {
                "x_title": "testclient",
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "total_tokens": 7,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "cost": 0.001,
                "gateway_model": "demo-model",
                "operation": "chat",
                "provider": "devbox",
                "request_id": "req-789",
                "model": "zai.glm-5",
            },
        )

    def test_get_token_usage_handles_null_usage_details_without_dropping_fields(self):
        with patch.object(stream_observer.logging, "error") as logging_error_mock:
            tokens_usage = stream_observer.get_token_usage(
                {
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                        "cost": 0.001,
                        "prompt_tokens_details": None,
                        "completion_tokens_details": None,
                    },
                    "model": "provider-model",
                    "provider": "provider-name",
                    "request_id": "req-null-details",
                }
            )

        logging_error_mock.assert_not_called()
        self.assertEqual(
            tokens_usage,
            {
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "total_tokens": 7,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "cost": 0.001,
                "cost_saved": 0,
                "is_estimated": False,
                "provider": "provider-name",
                "request_id": "req-null-details",
                "model": "provider-model",
            },
        )

    def test_usage_stats_are_recorded_for_anthropic_messages_endpoint(self):
        """Проверка, что статистика собирается для Anthropic /v1/messages эндпоинта."""
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/messages")
        async def anthropic_messages(request: Request):
            await request.body()
            request.state.llmgateway_provider = "anthropic"
            request.state.llmgateway_provider_model = "claude-sonnet-4-20250514"
            return JSONResponse(
                content={
                    "id": "msg_123",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hello"}],
                    "model": "claude-sonnet-4-20250514",
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                    },
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post(
                            "/v1/messages",
                            json={
                                "model": "claude-sonnet-4-20250514",
                                "max_tokens": 100,
                                "messages": [{"role": "user", "content": "Hi"}],
                            },
                        )

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = observability_mock.call_args.args[3]
        self.assertEqual(call_args["gateway_model"], "claude-sonnet-4-20250514")
        self.assertEqual(call_args["provider"], "anthropic")
        # Для Anthropic /v1/messages должен быть тип операции "messages", а не "chat"
        self.assertEqual(call_args["operation"], "messages")
        # Проверка конвертации Anthropic input_tokens/output_tokens в стандартный формат
        self.assertEqual(call_args["prompt_tokens"], 10)
        self.assertEqual(call_args["completion_tokens"], 5)
        self.assertEqual(call_args["total_tokens"], 15)
        self.assertGreaterEqual(call_args["duration_ms"], 0)

    def test_usage_stats_use_chat_operation_for_openai_completions(self):
        """Проверка, что для OpenAI /v1/chat/completions используется operation='chat'."""
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "openai"
            request.state.llmgateway_provider_model = "gpt-4"
            return JSONResponse(
                content={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "hello",
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                        "cost": 0.001,
                    },
                    "model": "gpt-4",
                    "request_id": "req-456",
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post("/v1/chat/completions", json={"model": "demo-model"})

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = observability_mock.call_args.args[3]
        self.assertEqual(call_args["operation"], "chat")
        self.assertEqual(call_args["provider"], "openai")
        self.assertEqual(call_args["model"], "gpt-4")
        self.assertGreaterEqual(call_args["duration_ms"], 0)

    def test_usage_stats_calculate_cost_from_local_rates_when_upstream_omits_cost(self):
        app = FastAPI()
        _install_chat_logging(
            app,
            tokens_usage_db=self._fake_db,
            cost_rate_registry={
                ("openai", "gpt-4"): ModelCostRates(1000, 2000),
            },
        )

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "openai"
            request.state.llmgateway_provider_model = "gpt-4"
            return JSONResponse(
                content={
                    "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                    },
                    "model": "gpt-4",
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post("/v1/chat/completions", json={"model": "demo-model"})

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = observability_mock.call_args.args[3]
        self.assertAlmostEqual(call_args["cost"], 0.011, places=6)

    def test_usage_stats_preserve_explicit_upstream_zero_cost(self):
        app = FastAPI()
        _install_chat_logging(
            app,
            tokens_usage_db=self._fake_db,
            cost_rate_registry={
                ("openai", "gpt-4"): ModelCostRates(1000, 2000),
            },
        )

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "openai"
            request.state.llmgateway_provider_model = "gpt-4"
            return JSONResponse(
                content={
                    "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                        "cost": 0,
                    },
                    "model": "gpt-4",
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post("/v1/chat/completions", json={"model": "demo-model"})

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = observability_mock.call_args.args[3]
        self.assertEqual(call_args["cost"], 0)

    def test_usage_stats_are_recorded_for_responses_endpoint(self):
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/responses")
        async def responses(request: Request):
            await request.body()
            request.state.llmgateway_provider = "openai"
            request.state.llmgateway_provider_model = "gpt-4.1"
            request.state.llmgateway_gateway_model = "gateway-model"
            request.state.llmgateway_operation = "chat"
            return JSONResponse(
                content={
                    "id": "resp_123",
                    "object": "response",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Hello",
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15,
                    },
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post("/v1/responses", json={"model": "gateway-model", "input": "Hi"})

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = dict(observability_mock.call_args.args[3])
        self.assertGreaterEqual(call_args.pop("duration_ms"), 0)
        self.assertEqual(
            call_args,
            {
                "x_title": "testclient",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "cost": 0,
                "gateway_model": "gateway-model",
                "operation": "chat",
                "provider": "openai",
                "model": "gpt-4.1",
            },
        )

    def test_streaming_responses_usage_stats_are_recorded_from_response_completed_event(self):
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/responses")
        async def responses(request: Request):
            await request.body()
            request.state.llmgateway_provider = "openai"
            request.state.llmgateway_provider_model = "gpt-4.1"

            async def body():
                yield b'data: {"type":"response.output_text.delta","response_id":"resp_1","output_index":0,"content_index":0,"delta":"Hello"}\n\n'
                yield b'data: {"type":"response.completed","response":{"id":"resp_1","usage":{"input_tokens":7,"output_tokens":2,"total_tokens":9}}}\n\n'
                yield b'data: [DONE]\n\n'

            return StreamingResponse(body(), media_type="text/event-stream")

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        with client.stream(
                            "POST",
                            "/v1/responses",
                            json={"model": "gateway-model", "input": "Hi"},
                        ) as response:
                            _ = response.read()

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = dict(observability_mock.call_args.args[3])
        self.assertGreaterEqual(call_args.pop("duration_ms"), 0)
        self.assertEqual(
            call_args,
            {
                "x_title": "testclient",
                "prompt_tokens": 7,
                "completion_tokens": 2,
                "total_tokens": 9,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "cost": 0,
                "gateway_model": "gateway-model",
                "operation": "chat",
                "provider": "openai",
                "model": "gpt-4.1",
            },
        )

    def test_streaming_observability_path_enriches_request_metadata(self):
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/responses")
        async def responses(request: Request):
            await request.body()
            request.state.llmgateway_provider = "openai"
            request.state.llmgateway_provider_model = "gpt-4.1"
            request.state.llmgateway_request_id = "req-stream"
            request.state.api_key_id = 42
            request.state.llmgateway_upstream_key_fingerprint = "fp-stream"

            async def body():
                yield b'data: {"type":"response.output_text.delta","response_id":"resp_1","output_index":0,"content_index":0,"delta":"Hello"}\n\n'
                yield b'data: {"type":"response.completed","response":{"id":"resp_1","usage":{"input_tokens":7,"output_tokens":2,"total_tokens":9}}}\n\n'
                yield b'data: [DONE]\n\n'

            return StreamingResponse(body(), media_type="text/event-stream")

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        with client.stream(
                            "POST",
                            "/v1/responses",
                            json={"model": "gateway-model", "input": "Hi"},
                            headers={"X-Title": " tgBot "},
                        ) as response:
                            _ = response.read()

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_called_once()
        call_args = dict(observability_mock.call_args.args[3])
        self.assertEqual(call_args["request_id"], "req-stream")
        self.assertEqual(call_args["api_key_id"], 42)
        self.assertEqual(call_args["upstream_key_fingerprint"], "fp-stream")
        self.assertEqual(call_args["x_title"], "tgBot")
        self.assertEqual(call_args["gateway_model"], "gateway-model")
        self.assertEqual(call_args["provider"], "openai")
        self.assertEqual(call_args["model"], "gpt-4.1")

    def test_messages_count_tokens_requests_are_not_recorded_in_usage_stats(self):
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/messages/count_tokens")
        async def count_tokens():
            return JSONResponse(content={"input_tokens": 42})

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(stream_observer, "write_log") as write_log_mock:
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post(
                            "/v1/messages/count_tokens",
                            json={
                                "model": "claude-sonnet-4-20250514",
                                "messages": [{"role": "user", "content": "Hi"}],
                            },
                            headers={"anthropic-version": "2023-06-01"},
                        )

        self.assertEqual(response.status_code, 200)
        write_log_mock.assert_not_called()
        observability_mock.assert_not_called()

    def test_disabled_chat_logging_drops_request_body_but_preserves_prompt_estimate(self):
        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            await request.body()
            request.state.llmgateway_provider = "openai"
            request.state.llmgateway_provider_model = "gpt-4o"
            return JSONResponse(
                content={
                    "choices": [{"message": {"role": "assistant", "content": "hello world"}}],
                    "model": "gpt-4o",
                }
            )

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(
                stream_observer,
                "record_chat_observability",
                wraps=stream_observer.record_chat_observability,
            ) as observability_mock:
                with TestClient(app) as client:
                    response = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gpt-4o",
                            "messages": [{"role": "user", "content": "Explain gravity briefly."}],
                        },
                    )

        self.assertEqual(response.status_code, 200)
        observability_mock.assert_called_once()
        # Full request body string is not retained when log_chat_messages is False.
        self.assertEqual(observability_mock.call_args.args[1], "")
        estimated_prompt = observability_mock.call_args.kwargs.get("estimated_prompt_tokens")
        self.assertIsNotNone(estimated_prompt)
        self.assertGreater(estimated_prompt, 0)
        usage = observability_mock.call_args.args[3]
        self.assertEqual(usage["prompt_tokens"], estimated_prompt)
        self.assertTrue(usage["is_estimated"])

    def test_captured_request_body_clears_buffer_after_read(self):
        from llm_gateway_core.middleware.response_observation import ResponseObservationSession

        session = ResponseObservationSession()
        session.enable_request_capture(1024)
        session.observe_receive(
            {"type": "http.request", "body": b'{"hello":"world"}', "more_body": False}
        )

        first = session.captured_request_body()
        self.assertEqual(first, b'{"hello":"world"}')
        self.assertEqual(len(session._captured_body), 0)

    def test_disabled_chat_logging_offloads_prompt_estimate_from_event_loop(self):
        import threading

        app = FastAPI()
        _install_chat_logging(app, tokens_usage_db=self._fake_db)
        event_loop_thread_id: list[int] = []
        estimate_thread_ids: list[int] = []

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            event_loop_thread_id.append(threading.get_ident())
            await request.body()
            request.state.llmgateway_provider = "openai"
            request.state.llmgateway_provider_model = "gpt-4o"
            return JSONResponse(
                content={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "model": "gpt-4o",
                }
            )

        original_estimate = chat_logging.estimate_prompt_tokens

        def _tracking_estimate(body: str, model: str | None) -> int:
            estimate_thread_ids.append(threading.get_ident())
            return original_estimate(body, model)

        with patch.object(chat_logging.settings, "log_chat_messages", False):
            with patch.object(
                chat_logging,
                "estimate_prompt_tokens",
                side_effect=_tracking_estimate,
            ):
                with patch.object(
                    stream_observer,
                    "record_chat_observability",
                    wraps=stream_observer.record_chat_observability,
                ) as observability_mock:
                    with TestClient(app) as client:
                        response = client.post(
                            "/v1/chat/completions",
                            json={
                                "model": "gpt-4o",
                                "messages": [{"role": "user", "content": "Hello async estimate."}],
                            },
                        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(event_loop_thread_id), 1)
        self.assertEqual(len(estimate_thread_ids), 1)
        self.assertNotEqual(estimate_thread_ids[0], event_loop_thread_id[0])
        estimated_prompt = observability_mock.call_args.kwargs.get("estimated_prompt_tokens")
        self.assertIsNotNone(estimated_prompt)
        self.assertGreater(estimated_prompt, 0)


if __name__ == "__main__":
    unittest.main()
