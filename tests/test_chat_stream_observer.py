"""End-to-end characterization of the chat stream observer.

These tests deliberately avoid patching module seams (``write_log``,
``record_chat_observability``): they drive a real ``ChunkProcessor`` through a
stream and check the produced usage and log file, so a pure move of the code
must keep them green with only the import line changed.
"""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import MagicMock, patch

from starlette.requests import Request

from llm_gateway_core.config.settings import settings
from llm_gateway_core.chat.stream_observer import ChunkProcessor
from tests._async_compat import run_async
from tests.runtime_test_support import make_app_services


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = PROJECT_ROOT / "tests"
CHAT_LOGGING_MODULE = "llm_gateway_core.middleware.chat_logging"
# Names that moved from middleware/chat_logging.py to chat/stream_observer.py.
# Patching them on the middleware would not affect the observer, so tests must
# target chat.stream_observer instead. ChunkProcessor, _extract_operation_from_url
# and _safe_stream_request_id are imported into the middleware and stay patchable there.
MOVED_OBSERVER_NAMES = frozenset(
    {
        "_STREAM_END",
        "_STREAM_ABORT",
        "STREAM_CHUNK_QUEUE_MAXSIZE",
        "STREAM_LOG_CAPTURE_MAX_CHARS",
        "STREAM_TOOL_STATE_MAX_ITEMS",
        "STREAM_TOOL_STATE_KEY_MAX_BYTES",
        "STREAM_LOG_TRUNCATION_MARKER",
        "_LOG_CLEANUP_INTERVAL",
        "_log_write_counter",
        "write_log",
        "record_chat_observability",
        "_record_chat_observability_with_rates",
        "_log_rtk_compression_stats",
        "enrich_tokens_usage",
        "_merge_request_usage_tracker",
        "_record_upstream_tokens_for_request",
        "get_token_usage",
    }
)

_CONFIG_LOADER = SimpleNamespace(fallback_rules={})
_COST_RATE_REGISTRY = MappingProxyType({})


def _sse(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"


def _make_request(path: str) -> Request:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [],
            "query_string": b"",
        }
    )
    request.state.llmgateway_provider = "provider-a"
    request.state.llmgateway_provider_model = "upstream-model"
    request.state.llmgateway_upstream_key_fingerprint = "fp-1"
    return request


def _run_stream(
    path: str,
    chunks: list[bytes],
    *,
    req_headers: dict,
    req_body: str,
    operation: str,
):
    upstream_state = MagicMock()
    request = _make_request(path)

    async def scenario():
        processor = ChunkProcessor(
            req_headers,
            req_body,
            True,
            services=make_app_services(upstream_routing_state=upstream_state),
            config_loader=_CONFIG_LOADER,
            cost_rate_registry=_COST_RATE_REGISTRY,
            gateway_model="gateway-model",
            operation=operation,
            request=request,
        )
        processor.start()
        for chunk in chunks:
            await processor.enqueue_chunk(chunk)
        await processor.finish()
        finished = await processor.wait(timeout=5.0)
        return processor, finished

    with tempfile.TemporaryDirectory() as temp_dir:
        log_dir = Path(temp_dir) / "logs"
        with (
            patch.dict(os.environ, {"LLMGATEWAY_LOG_DIR": os.fspath(log_dir)}, clear=False),
            patch.object(settings, "log_chat_messages", True),
        ):
            processor, finished = run_async(scenario())
        log_files = list(log_dir.glob("*.txt"))
        log_contents = [path.read_text(encoding="utf-8") for path in log_files]
    return processor, finished, upstream_state, log_contents


class ChatStreamObserverCharacterizationTests(unittest.TestCase):
    def test_openai_stream_produces_usage_log_and_upstream_tokens(self):
        chunks = [
            _sse({"choices": [{"delta": {"reasoning": "think first"}}]}),
            _sse({"choices": [{"delta": {"content": "Hello"}}]}),
            _sse({"choices": [{"delta": {"content": " world"}}]}),
            _sse(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                        "completion_tokens_details": {"reasoning_tokens": 3},
                        "cost": 0.25,
                    },
                }
            ),
            b"data: [DONE]\n\n",
        ]

        processor, finished, upstream_state, logs = _run_stream(
            "/v1/chat/completions",
            chunks,
            req_headers={"Authorization": "Bearer top-secret", "X-Trace": "abc"},
            req_body='{"model":"gateway-model","messages":[{"role":"user","content":"hi"}]}',
            operation="chat",
        )

        self.assertTrue(finished)
        usage = processor.tokens_usage
        self.assertEqual(usage["prompt_tokens"], 11)
        self.assertEqual(usage["completion_tokens"], 7)
        self.assertEqual(usage["reasoning_tokens"], 3)
        self.assertEqual(usage["total_tokens"], 18)
        self.assertEqual(usage["cost"], 0.25)
        self.assertEqual(usage["provider"], "provider-a")
        self.assertEqual(usage["model"], "upstream-model")
        self.assertEqual(usage["gateway_model"], "gateway-model")
        self.assertEqual(usage["operation"], "chat")
        upstream_state.record_tokens.assert_called_once_with(
            "provider-a", "upstream-model", "fp-1", 18
        )

        self.assertEqual(len(logs), 1)
        log_content = logs[0]
        self.assertNotIn("top-secret", log_content)
        self.assertIn("X-Trace", log_content)
        self.assertIn('"model": "gateway-model"', log_content)
        self.assertIn("[Reasoning]:\nthink first", log_content)
        self.assertIn("[Response]:\nHello", log_content)
        self.assertIn("[Response]:\n world", log_content)
        self.assertIn("Input: 11", log_content)
        self.assertIn("Output: 7", log_content)
        self.assertIn("Reasoning: 3", log_content)
        self.assertIn("Cost: $0.250000", log_content)
        self.assertIn("Model: upstream-model", log_content)

    def test_anthropic_stream_keeps_cumulative_usage_and_tool_input(self):
        chunks = [
            b"event: message_start\n"
            + _sse(
                {
                    "type": "message_start",
                    "message": {"usage": {"input_tokens": 20, "output_tokens": 1}},
                }
            ),
            b"event: content_block_start\n"
            + _sse(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": {},
                    },
                }
            ),
            b"event: content_block_delta\n"
            + _sse(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"city":"Pa'},
                }
            ),
            b"event: content_block_delta\n"
            + _sse(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": 'ris"}'},
                }
            ),
            # An intermediate usage event with zeros must not reset earlier counts.
            b"event: message_delta\n"
            + _sse(
                {
                    "type": "message_delta",
                    "delta": {},
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                }
            ),
            b"event: message_delta\n"
            + _sse(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {"output_tokens": 9},
                }
            ),
            b"event: message_stop\n" + _sse({"type": "message_stop"}),
        ]

        processor, finished, upstream_state, logs = _run_stream(
            "/v1/messages",
            chunks,
            req_headers={"x-api-key": "anthropic-secret"},
            req_body='{"model":"gateway-model","messages":[{"role":"user","content":"weather?"}]}',
            operation="messages",
        )

        self.assertTrue(finished)
        usage = processor.tokens_usage
        self.assertEqual(usage["prompt_tokens"], 20)
        self.assertEqual(usage["completion_tokens"], 9)
        self.assertEqual(usage["total_tokens"], 29)
        self.assertEqual(usage["operation"], "messages")
        upstream_state.record_tokens.assert_called_once_with(
            "provider-a", "upstream-model", "fp-1", 29
        )

        self.assertEqual(len(logs), 1)
        log_content = logs[0]
        self.assertNotIn("anthropic-secret", log_content)
        self.assertIn("[Tool Use: get_weather]", log_content)
        self.assertIn('{"city":"Paris"}', log_content)
        self.assertIn("Input: 20", log_content)
        self.assertIn("Output: 9", log_content)


def _moved_name_patches_on_chat_logging(source: str) -> list[str]:
    tree = ast.parse(source)
    aliases = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "llm_gateway_core.middleware"
        for alias in node.names
        if alias.name == "chat_logging"
    } | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == CHAT_LOGGING_MODULE and alias.asname
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            prefix = f"{CHAT_LOGGING_MODULE}."
            if node.value.startswith(prefix):
                name = node.value[len(prefix):].split(".", 1)[0]
                if name in MOVED_OBSERVER_NAMES:
                    found.append(f"{node.lineno}: {node.value}")
        elif (
            isinstance(node, ast.Call)
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in aliases
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in MOVED_OBSERVER_NAMES
        ):
            found.append(f"{node.lineno}: {node.args[0].id}.{node.args[1].value}")
    return sorted(found)


def test_tests_never_patch_moved_observer_names_on_chat_logging() -> None:
    violations = {
        path.relative_to(PROJECT_ROOT).as_posix(): found
        for path in sorted(TESTS_ROOT.rglob("*.py"))
        if "__pycache__" not in path.parts
        and path.name != Path(__file__).name
        and (found := _moved_name_patches_on_chat_logging(path.read_text(encoding="utf-8")))
    }

    assert violations == {}


def test_moved_observer_patch_guard_detects_string_and_object_patches() -> None:
    source = (
        "from llm_gateway_core.middleware import chat_logging as cl\n"
        "patch('llm_gateway_core.middleware.chat_logging.write_log')\n"
        "patch.object(cl, '_log_write_counter', 0)\n"
        "patch.object(cl, 'ChunkProcessor')\n"
        "patch('llm_gateway_core.middleware.chat_logging._safe_stream_request_id')\n"
    )

    assert _moved_name_patches_on_chat_logging(source) == [
        "2: llm_gateway_core.middleware.chat_logging.write_log",
        "3: cl._log_write_counter",
    ]


def test_moved_observer_names_live_only_in_stream_observer() -> None:
    from llm_gateway_core.chat import stream_observer
    from llm_gateway_core.middleware import chat_logging

    for name in MOVED_OBSERVER_NAMES:
        presence = hasattr(stream_observer, name), hasattr(chat_logging, name)
        assert presence == (True, False), name
    assert chat_logging.ChunkProcessor is stream_observer.ChunkProcessor


if __name__ == "__main__":
    unittest.main()
