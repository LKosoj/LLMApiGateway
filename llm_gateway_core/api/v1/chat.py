import base64
import json
import logging
from typing import TYPE_CHECKING, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.datastructures import UploadFile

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
video_analysis_router = APIRouter()
ONEVISION_MODEL = 'llmgateway/onevision'
MP4_LIMIT = 16 * 1024**2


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
    if request_body_json.get('model') == ONEVISION_MODEL and request_body_json.get('stream'):
        raise HTTPException(400, 'OneVision requires stream=false.')
    return await chat_entrypoints._dispatch_chat_request(
        request,
        request_body_json,
        accounting_handoff=get_chat_terminal_handoff(request),
    )


@video_analysis_router.post('/video/analyze')
async def analyze_video(request: Request):
    """Submit one MP4 through the OneVision chat route, without a second HTTP hop."""
    enforce_virtual_key_access(request, ONEVISION_MODEL)
    if request.headers.get('x-llmgateway-provider'):
        raise HTTPException(400, 'Direct provider selection is not supported for video analysis.')
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'multipart/form-data':
        raise HTTPException(415, 'Expected multipart/form-data with an MP4 file.')
    async with request.form(max_files=1, max_fields=4, max_part_size=65536) as form:
        if len(form) != len(form.multi_items()) or set(form) - {'file','model','prompt','max_tokens','stream'}:
            raise HTTPException(400, 'Duplicate or unsupported field.')
        if form.get('model', ONEVISION_MODEL) != ONEVISION_MODEL or form.get('stream','false') != 'false':
            raise HTTPException(400, 'Expected model=llmgateway/onevision and stream=false.')
        prompt = form.get('prompt', 'Опиши по порядку, что происходит в видео.')
        limit = form.get('max_tokens', '256')
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
            raise HTTPException(400, 'Expected a prompt of 1–16000 characters.')
        if not isinstance(limit, str) or len(limit) > 4 or not limit.isdecimal() or not 1 <= int(limit) <= 1024:
            raise HTTPException(400, 'Expected max_tokens in 1..1024.')
        upload = form.get('file')
        if not isinstance(upload, UploadFile):
            raise HTTPException(400, 'Missing MP4 file.')
        mime = (upload.content_type or '').partition(';')[0].strip().lower()
        if mime not in ('video/mp4', 'application/octet-stream'):
            raise HTTPException(415, 'Expected MP4 video.')
        if upload.size is not None and upload.size > MP4_LIMIT:
            raise HTTPException(413, 'MP4 limit: 16 MiB.')
        data = await upload.read(MP4_LIMIT + 1)
    if len(data) > MP4_LIMIT:
        raise HTTPException(413, 'MP4 limit: 16 MiB.')
    if len(data) < 16 or data[4:8] != b'ftyp':
        raise HTTPException(422, 'Invalid MP4 header.')
    # Bind only the text to chat accounting; never log multipart bytes or inline video.
    request.state.video_analysis_metadata = {'model': ONEVISION_MODEL, 'stream': False,
        'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': int(limit)}
    url = 'data:video/mp4;base64,' + base64.b64encode(data).decode('ascii')
    content = [{'type': 'video_url', 'video_url': {'url': url}}, {'type': 'text', 'text': prompt}]
    payload = {**request.state.video_analysis_metadata, 'messages': [{'role': 'user', 'content': content}]}
    return await chat_entrypoints._dispatch_chat_request(
        request, payload, enforce_model_access=False, accounting_handoff=get_chat_terminal_handoff(request),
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
