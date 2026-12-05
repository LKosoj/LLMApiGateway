import inspect
from unittest.mock import AsyncMock

from fastapi import FastAPI

from llm_gateway_core.api.v1 import chat
from llm_gateway_core.chat import attempt as chat_attempt
from llm_gateway_core.chat import entrypoints as chat_entrypoints
from llm_gateway_core.chat import dispatch as chat_dispatch
from llm_gateway_core.chat import streaming as chat_streaming
from llm_gateway_core.chat import dialects as chat_dialects
from llm_gateway_core.services.router_model import RouterModelService
from tests._async_compat import run_async


def test_chat_facade_preserves_seven_openapi_operations() -> None:
    app = FastAPI()
    app.include_router(chat.router, prefix="/chat", tags=["Chat Completions V1"])
    app.include_router(
        chat.router,
        prefix="/v1/chat",
        tags=["Chat Completions V1 (Double Prefix Compat)"],
    )
    app.include_router(chat.responses_router, tags=["OpenAI Responses V1"])
    app.include_router(chat.anthropic_router, tags=["Anthropic Messages V1"])
    app.include_router(
        chat.anthropic_router,
        prefix="/v1",
        tags=["Anthropic Messages V1 (Double Prefix Compat)"],
    )

    operations = {
        (path, method): (
            operation["operationId"],
            operation["summary"],
            operation["tags"],
        )
        for path, path_item in app.openapi()["paths"].items()
        for method, operation in path_item.items()
    }
    assert operations == {
        ("/chat/completions", "post"): (
            "chat_completions_chat_completions_post",
            "Chat Completions",
            ["Chat Completions V1"],
        ),
        ("/v1/chat/completions", "post"): (
            "chat_completions_v1_chat_completions_post",
            "Chat Completions",
            ["Chat Completions V1 (Double Prefix Compat)"],
        ),
        ("/responses", "post"): (
            "openai_responses_responses_post",
            "Openai Responses",
            ["OpenAI Responses V1"],
        ),
        ("/messages", "post"): (
            "anthropic_messages_messages_post",
            "Anthropic Messages",
            ["Anthropic Messages V1"],
        ),
        ("/messages/count_tokens", "post"): (
            "anthropic_messages_count_tokens_messages_count_tokens_post",
            "Anthropic Messages Count Tokens",
            ["Anthropic Messages V1"],
        ),
        ("/v1/messages", "post"): (
            "anthropic_messages_v1_messages_post",
            "Anthropic Messages",
            ["Anthropic Messages V1 (Double Prefix Compat)"],
        ),
        ("/v1/messages/count_tokens", "post"): (
            "anthropic_messages_count_tokens_v1_messages_count_tokens_post",
            "Anthropic Messages Count Tokens",
            ["Anthropic Messages V1 (Double Prefix Compat)"],
        ),
    }


def test_chat_facade_defines_endpoints_and_engine_lives_in_chat_package() -> None:
    assert chat.chat_completions.__module__ == chat.__name__
    assert chat.openai_responses.__module__ == chat.__name__
    assert chat.anthropic_messages.__module__ == chat.__name__
    assert chat.anthropic_messages_count_tokens.__module__ == chat.__name__
    assert chat_dialects._anthropic_request_to_openai_payload.__module__ == chat_dialects.__name__
    assert chat_dialects._openai_response_to_responses.__module__ == chat_dialects.__name__
    assert chat_streaming._openai_stream_to_anthropic.__module__ == chat_streaming.__name__
    assert chat_streaming._openai_stream_to_responses.__module__ == chat_streaming.__name__
    assert chat_dispatch._compute_retry_sleep_seconds.__module__ == chat_dispatch.__name__
    assert chat_dispatch._require_model_rotation_db.__module__ == chat_dispatch.__name__
    assert chat_attempt.attempt_model_fallback_rule.__module__ == chat_attempt.__name__
    assert chat_entrypoints._attempt_model_fallback_rule.__module__ == chat_entrypoints.__name__
    assert chat_entrypoints._dispatch_chat_request.__module__ == chat_entrypoints.__name__
    for seam in ("make_llm_request", "_attempt_model_fallback_rule", "_dispatch_chat_request", "classify_error"):
        assert not hasattr(chat, seam), f"facade must not re-export patch seam {seam}"


def test_attempt_wrapper_forwards_current_entrypoint_patch_seams(monkeypatch) -> None:
    impl = AsyncMock(return_value=(None, "expected", 4))
    make_request = AsyncMock()
    asyncio_hook = object()
    logging_hook = object()
    classify_hook = object()
    provider_auth_hook = object()
    monkeypatch.setattr(chat_entrypoints, "_attempt_model_fallback_rule_impl", impl)
    monkeypatch.setattr(chat_entrypoints, "make_llm_request", make_request)
    monkeypatch.setattr(chat_entrypoints, "asyncio", asyncio_hook)
    monkeypatch.setattr(chat_entrypoints, "logging", logging_hook)
    monkeypatch.setattr(chat_entrypoints, "classify_error", classify_hook)
    monkeypatch.setattr(chat_entrypoints, "resolve_provider_auth_material", provider_auth_hook)

    result = run_async(
        chat_entrypoints._attempt_model_fallback_rule(
            object(),
            object(),
            {},
            "gateway-model",
            {},
            {},
            False,
            proxy_http_clients={},
            upstream_routing_state=object(),
        )
    )

    assert result == (None, "expected", 4)
    kwargs = impl.await_args.kwargs
    assert kwargs["make_llm_request_hook"] is make_request
    assert kwargs["asyncio_hook"] is asyncio_hook
    assert kwargs["logging_hook"] is logging_hook
    assert kwargs["classify_error_hook"] is classify_hook
    assert kwargs["resolve_provider_auth_material_hook"] is provider_auth_hook
    assert kwargs["stop_on_client_disconnect"] is False


def test_dispatch_wrapper_forwards_current_fallback_and_logging_hooks(monkeypatch) -> None:
    impl = AsyncMock(return_value={"ok": True})
    fallback_hook = AsyncMock()
    logging_hook = object()
    monkeypatch.setattr(chat_entrypoints, "_dispatch_chat_request_impl", impl)
    monkeypatch.setattr(chat_entrypoints, "_attempt_model_fallback_rule", fallback_hook)
    monkeypatch.setattr(chat_entrypoints, "logging", logging_hook)

    result = run_async(chat_entrypoints._dispatch_chat_request(object(), {"model": "gateway-model"}))

    assert result == {"ok": True}
    kwargs = impl.await_args.kwargs
    assert kwargs["attempt_model_fallback_rule_hook"] is fallback_hook
    assert kwargs["logging_hook"] is logging_hook
    assert kwargs["dispatch_chat_request_hook"] is chat_entrypoints._dispatch_chat_request


def test_router_service_requires_an_injected_dispatch() -> None:
    for method in (
        RouterModelService.run,
        RouterModelService.run_stream,
        RouterModelService.run_observed,
        RouterModelService._dispatch_selected_target,
    ):
        parameter = inspect.signature(method).parameters["dispatch"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty


def test_stream_event_formatters_preserve_exact_sse_bytes() -> None:
    assert chat_streaming._format_anthropic_sse_event("message_stop", {"type": "message_stop"}) == (
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )
    assert chat_streaming._format_responses_sse_event({"type": "response.completed", "id": "r-1"}) == (
        b'data: {"id":"r-1","type":"response.completed"}\n\n'
    )
    assert inspect.signature(chat_entrypoints._attempt_model_fallback_rule).parameters["proxy_http_clients"].kind is (
        inspect.Parameter.KEYWORD_ONLY
    )
