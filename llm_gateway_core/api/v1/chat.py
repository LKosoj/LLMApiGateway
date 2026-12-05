import json
import logging
from typing import TYPE_CHECKING, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ...chat import entrypoints as chat_entrypoints
from ...chat.accounting import get_chat_terminal_handoff
from ...chat.dialects import (
    _anthropic_request_to_openai_payload,
    _estimate_input_tokens,
    _openai_response_to_anthropic,
    _openai_response_to_responses,
    _resolve_model_name_for_token_count,
    _translate_responses_request,
)
from ...chat.streaming import (
    _openai_stream_to_anthropic,
    _openai_stream_to_responses,
    _update_request_usage_tracker,
)
from ...config.settings import settings
from ...services.access_control import enforce_virtual_key_access
from ...services.prompt_cache_markers import has_client_cache_markers, remove_cache_markers
from ...utils.gzip_utils import GzipPayloadTooLarge, decompress_gzip_bounded
from ...utils.text_sanitize import sanitize_payload

if TYPE_CHECKING:
    from ...services.runtime_config import RuntimeSnapshot

router = APIRouter()
anthropic_router = APIRouter()
responses_router = APIRouter()


def _read_json_request_body(request_body_bytes: bytes, endpoint_name: str, request: Request = None) -> dict:
    if not request_body_bytes:
        return {}

    # Handle GZip compression in request body
    if request and "gzip" in request.headers.get("content-encoding", "").lower():
        try:
            request_body_bytes = decompress_gzip_bounded(
                request_body_bytes,
                settings.max_request_body_bytes,
            )
        except GzipPayloadTooLarge as exc:
            logging.warning(
                "Decompressed GZip request body exceeds limit for %s: %s",
                endpoint_name,
                exc,
            )
            raise HTTPException(
                status_code=413,
                detail="Decompressed request body too large",
            ) from exc
        except Exception as e:
            logging.warning(f"Failed to decompress GZip request body for {endpoint_name}: {e}")

    try:
        request_body_json = json.loads(request_body_bytes.decode("utf-8"))
        if not isinstance(request_body_json, dict):
            raise ValueError("Request body must be a JSON object")
        return sanitize_payload(request_body_json)
    except Exception as e:
        logging.error(f"Error reading request body for {endpoint_name}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"Error reading request body: {str(e)}") from e


@router.post("/completions")
async def chat_completions(request: Request):
    request_body_bytes = await request.body()
    request_body_json = _read_json_request_body(request_body_bytes, "/v1/chat/completions", request)
    return await chat_entrypoints._dispatch_chat_request(
        request,
        request_body_json,
        accounting_handoff=get_chat_terminal_handoff(request),
    )


@responses_router.post("/responses")
async def openai_responses(request: Request):
    request_body_bytes = await request.body()
    responses_payload = _read_json_request_body(request_body_bytes, "/v1/responses", request)
    openai_payload, requested_model, web_search_bindings = _translate_responses_request(responses_payload)
    request.state.llmgateway_original_responses_payload = responses_payload

    # Set metadata for stats
    request.state.llmgateway_gateway_model = requested_model
    request.state.llmgateway_operation = "chat"

    if web_search_bindings:
        from .responses_web_search import (
            complete_responses_web_search,
            responses_chat_to_sse,
        )

        client_streams = bool(openai_payload.get("stream"))
        response_data = await complete_responses_web_search(
            request,
            openai_payload,
            web_search_bindings,
            dispatch=chat_entrypoints._dispatch_chat_request,
        )
        _update_request_usage_tracker(request, response_data.get("usage"))
        if client_streams:
            return responses_chat_to_sse(response_data, requested_model)
        return _openai_response_to_responses(response_data, requested_model)

    response_data = await chat_entrypoints._dispatch_chat_request(
        request,
        openai_payload,
        accounting_handoff=get_chat_terminal_handoff(request),
    )

    if openai_payload.get("stream", False):
        if not isinstance(response_data, StreamingResponse):
            raise HTTPException(status_code=500, detail="Internal server error: expected streaming response")
        return _openai_stream_to_responses(response_data, requested_model, request=request)

    if not isinstance(response_data, dict):
        raise HTTPException(status_code=500, detail="Internal server error: expected JSON response")
    _update_request_usage_tracker(request, response_data.get("usage"))
    return _openai_response_to_responses(response_data, requested_model)


@anthropic_router.post("/messages")
async def anthropic_messages(request: Request):
    request_body_bytes = await request.body()
    anthropic_payload = _read_json_request_body(request_body_bytes, "/v1/messages", request)

    requested_model = anthropic_payload.get("model")
    if requested_model:
        request.state.llmgateway_gateway_model = requested_model
    request.state.llmgateway_operation = "chat"

    # Preserve the raw Anthropic payload so that native Anthropic providers in
    # the fallback chain receive it verbatim, without a lossy round-trip
    # through the OpenAI shape (cache_control, thinking, metadata, ...).
    request.state.llmgateway_original_anthropic_payload = anthropic_payload

    # The shared OpenAI shape stays marker-free (Fusion, Router, budgets and
    # targets without prompt_cache=auto see it unchanged). The marked messages
    # are kept aside for attempts to targets with prompt_cache=auto.
    openai_payload, requested_model = _anthropic_request_to_openai_payload(
        remove_cache_markers(anthropic_payload)
    )
    if has_client_cache_markers(anthropic_payload):
        marked_payload, _ = _anthropic_request_to_openai_payload(anthropic_payload)
        request.state.llmgateway_cache_marked_messages = (
            openai_payload.get("messages"),
            marked_payload.get("messages"),
        )
    response_data = await chat_entrypoints._dispatch_chat_request(
        request,
        openai_payload,
        accounting_handoff=get_chat_terminal_handoff(request),
    )

    # A native Anthropic provider in the fallback chain produces an Anthropic-shaped
    # response already; forward it verbatim instead of round-tripping through OpenAI.
    is_anthropic_raw = bool(
        getattr(request.state, "llmgateway_response_is_anthropic_raw", False)
    )

    if openai_payload.get("stream", False):
        if not isinstance(response_data, StreamingResponse):
            raise HTTPException(status_code=500, detail="Internal server error: expected streaming response")
        if is_anthropic_raw:
            return response_data
        return _openai_stream_to_anthropic(request, response_data, requested_model)
    if not isinstance(response_data, dict):
        raise HTTPException(status_code=500, detail="Internal server error: expected JSON response")
    _update_request_usage_tracker(request, response_data.get("usage"))
    if is_anthropic_raw:
        return response_data
    return _openai_response_to_anthropic(response_data, requested_model)


@anthropic_router.post("/messages/count_tokens")
async def anthropic_messages_count_tokens(request: Request):
    runtime_snapshot = cast("RuntimeSnapshot", request.state.runtime_snapshot)
    config_loader_instance = runtime_snapshot.config_loader
    request_body_bytes = await request.body()
    anthropic_payload = _read_json_request_body(request_body_bytes, "/v1/messages/count_tokens", request)
    openai_payload, requested_model = _anthropic_request_to_openai_payload(
        remove_cache_markers(anthropic_payload)
    )
    enforce_virtual_key_access(request, requested_model)

    provider_model_name = _resolve_model_name_for_token_count(config_loader_instance, requested_model)
    input_tokens = _estimate_input_tokens(openai_payload, provider_model_name)
    return {"input_tokens": input_tokens}
