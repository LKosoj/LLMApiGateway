import asyncio
import dataclasses
import json
import logging
import shutil
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, UTC
from functools import partial
from typing import TYPE_CHECKING, BinaryIO, cast

import httpx
from fastapi import APIRouter, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from ..accounting_http import AccountingHttpUse, accounting_error_response
from ...config.loader import ConfigLoader, OperationRoute, REQUEST_FORMAT_NVIDIA_RIVA_GRPC, resolve_provider_config_api_key
from ...config.settings import settings
from ...services.access_control import enforce_virtual_key_access
from ...services.accounting import AccountingError, BillingPolicy, BillingUnit
from ...services.operation_accounting import (
    OperationTerminalObservation,
    parse_synthesized_operation_observation,
    parse_upstream_operation_observation,
)
from ...services.payload_transform import apply_payload_transforms
from ...services.provider_auth import resolve_provider_auth_headers
from ...services.request_handler import OperationDispatcher, normalize_retry_settings
from ...services.upstream_routing_state import fingerprint_api_key
from .audio_adapters import (
    sanitize_nvidia_riva_request_payload,
    transcribe_with_nvidia_riva_grpc,
)
from .audio_speakers import merge_transcription_with_diarization
from .neuraldeep_music import generate_neuraldeep_music
from .operation_fallback_log import record_operation_route_attempt
from .operation_proxy import (
    DownstreamHTTPException,
    extract_downstream_error_detail,
    proxy_json_raw_to_downstream,
    proxy_multipart_raw_to_downstream,
    read_json_request_body,
    request_duration_ms,
    sanitize_target_url_for_log,
    should_retry_operation_status,
    sleep_before_retry,
)
from .operation_accounting import (
    OperationTerminalOwner,
    finalize_buffered_operation,
    release_operation_if_open,
    take_operation_terminal_owner,
)
from .operation_runtime import (
    MultipartFilePayload,
    ValidatedUpload,
    admit_upload_processing,
    validate_upload_limited,
)

if TYPE_CHECKING:
    from ...services.runtime_config import AppServices, RuntimeSnapshot

logger = logging.getLogger(__name__)

router = APIRouter()
AUDIO_SPEECH_SECTION = "audio_speech"
AUDIO_SPEECH_OPERATION = "audio_speech"
AUDIO_TRANSCRIPTIONS_SECTION = "audio_transcriptions"
AUDIO_TRANSCRIPTION_OPERATION = "audio_transcription"
AUDIO_DIARIZATIONS_SECTION = "audio_diarizations"
AUDIO_DIARIZATION_OPERATION = "audio_diarization"
AUDIO_SPEAKER_TRANSCRIPTIONS_SECTION = "audio_speaker_transcriptions"
SPEAKER_TRANSCRIPTION_RESPONSE_FORMATS = frozenset({"json", "verbose_json", "text"})
AUDIO_TRANSCRIPTION_DOWNSTREAM_TIMEOUT = httpx.Timeout(connect=30.0, read=1200.0, write=60.0, pool=30.0)
TRUTHY_FORM_VALUES = frozenset({"1", "on", "true", "yes"})
PROTECTED_AUDIO_CUSTOM_PARAM_KEYS = frozenset({"file", "model"})
PROTECTED_AUDIO_SPEECH_CUSTOM_PARAM_KEYS = frozenset({"input", "model"})
AUDIO_VOICES_DEFAULT_TARGET_PATH = "/voices"
MULTIPART_MAX_FIELDS = 64
MULTIPART_MAX_SCALAR_PART_BYTES = 64 * 1024


def _get_operation_runtime(
    request: Request,
) -> tuple[OperationDispatcher, httpx.AsyncClient, ConfigLoader, Mapping[str, httpx.AsyncClient]]:
    services = cast("AppServices", request.app.state.services)
    runtime_snapshot = cast("RuntimeSnapshot", request.state.runtime_snapshot)
    return (
        runtime_snapshot.operation_dispatcher,
        services.http_client,
        runtime_snapshot.config_loader,
        runtime_snapshot.proxy_http_clients,
    )


def _parse_form_field_value(value: object) -> object:
    if isinstance(value, str):
        return value.strip()
    return value


def _is_truthy_form_value(value: object) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() in TRUTHY_FORM_VALUES
    return False


def _append_scalar_form_value(payload: dict[str, object], field_name: str, field_value: object) -> None:
    if field_name not in payload:
        payload[field_name] = field_value
        return

    existing_value = payload[field_name]
    if isinstance(existing_value, list):
        existing_value.append(field_value)
        return

    payload[field_name] = [existing_value, field_value]


async def _validate_upload(value: UploadFile | StarletteUploadFile) -> ValidatedUpload:
    return await validate_upload_limited(
        value,
        default_filename="audio.bin",
        kind="audio",
        max_bytes=settings.audio_upload_max_bytes,
    )


@asynccontextmanager
async def _parse_audio_transcription_request(
    request: Request,
    *,
    endpoint_label: str = "Audio transcriptions",
    operation_label: str = "Audio transcription",
) -> AsyncIterator[tuple[str, dict[str, object], ValidatedUpload]]:
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" not in content_type:
        raise HTTPException(status_code=400, detail=f"{endpoint_label} endpoint expects multipart/form-data.")

    scalar_fields: dict[str, object] = {}
    upload_file: ValidatedUpload | None = None

    async with request.form(
        max_files=1,
        max_fields=MULTIPART_MAX_FIELDS,
        max_part_size=MULTIPART_MAX_SCALAR_PART_BYTES,
    ) as form:
        for key, value in form.multi_items():
            if isinstance(value, (UploadFile, StarletteUploadFile)):
                if key != "file":
                    raise HTTPException(status_code=400, detail=f"Unsupported multipart file field '{key}'.")
                if upload_file is not None:
                    raise HTTPException(status_code=400, detail="Only one 'file' is supported in request body.")
                upload_file = await _validate_upload(value)
                continue

            _append_scalar_form_value(scalar_fields, key, _parse_form_field_value(value))

        requested_model = scalar_fields.get("model")
        if not isinstance(requested_model, str) or not requested_model:
            raise HTTPException(status_code=400, detail="Missing 'model' in request body")

        if upload_file is None:
            raise HTTPException(status_code=400, detail="Missing 'file' in request body")

        if _is_truthy_form_value(scalar_fields.get("stream")):
            raise HTTPException(status_code=400, detail=f"{operation_label} streaming is not supported.")

        yield requested_model, scalar_fields, upload_file


async def _parse_audio_speech_request(request: Request) -> tuple[str, dict[str, object]]:
    content_type = request.headers.get("content-type", "").lower()
    if "application/json" not in content_type:
        raise HTTPException(status_code=400, detail="Audio speech endpoint expects application/json.")

    request_payload = await read_json_request_body(request, "audio speech")
    requested_model = request_payload.get("model")
    if not isinstance(requested_model, str) or not requested_model.strip():
        raise HTTPException(status_code=400, detail="Missing 'model' in request body")

    input_value = request_payload.get("input")
    if isinstance(input_value, list):
        # Multi-speaker input (OpenRouter-style): list of turns, each with its own text and optional voice.
        if not input_value or not all(
            isinstance(turn, dict) and isinstance(turn.get("text"), str) and turn["text"].strip()
            for turn in input_value
        ):
            raise HTTPException(
                status_code=400,
                detail="'input' list must contain turn objects with non-empty 'text'",
            )
    elif not isinstance(input_value, str) or not input_value.strip():
        raise HTTPException(status_code=400, detail="Missing 'input' in request body")

    if _is_truthy_form_value(request_payload.get("stream")):
        raise HTTPException(status_code=400, detail="Audio speech streaming is not supported.")

    return requested_model.strip(), request_payload


def _coerce_multipart_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, (str, int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _flatten_scalar_fields(payload: dict[str, object]) -> list[tuple[str, str]]:
    flattened: list[tuple[str, str]] = []
    for field_name, field_value in payload.items():
        if isinstance(field_value, list):
            for item in field_value:
                flattened.append((field_name, _coerce_multipart_scalar(item)))
            continue

        flattened.append((field_name, _coerce_multipart_scalar(field_value)))
    return flattened


def _build_route_payload(
    request_payload: dict[str, object],
    route,
) -> dict[str, object]:
    downstream_payload = dict(request_payload)
    downstream_payload["model"] = route.model

    for param_name, param_value in route.custom_body_params.items():
        if param_name.lower() in PROTECTED_AUDIO_CUSTOM_PARAM_KEYS:
            continue
        downstream_payload[param_name] = param_value

    return apply_payload_transforms(downstream_payload, route.payload_transforms)


def _build_speech_route_payload(
    request_payload: dict[str, object],
    route,
) -> dict[str, object]:
    downstream_payload = dict(request_payload)
    downstream_payload["model"] = route.model

    for param_name, param_value in route.custom_body_params.items():
        if param_name.lower() in PROTECTED_AUDIO_SPEECH_CUSTOM_PARAM_KEYS:
            continue
        downstream_payload[param_name] = param_value

    return apply_payload_transforms(downstream_payload, route.payload_transforms)


def _route_key_fingerprint(request: Request) -> str | None:
    fingerprint = getattr(request.state, "llmgateway_route_key_fingerprint", None)
    if isinstance(fingerprint, str) and fingerprint:
        return fingerprint
    return None


def _prepare_audio_request_state(
    request: Request,
    dispatcher: OperationDispatcher,
    route,
    *,
    gateway_model: str,
    operation: str = AUDIO_TRANSCRIPTION_OPERATION,
) -> tuple[int, float]:
    retry_settings = normalize_retry_settings(route.retry_count, route.retry_delay)

    request.state.llmgateway_gateway_model = gateway_model
    dispatcher.set_request_state(
        request=request,
        operation=operation,
        route=route,
        provider_name=route.provider,
        provider_model=route.model,
    )
    return retry_settings


async def _prepare_audio_http_request(
    request: Request,
    dispatcher: OperationDispatcher,
    route,
    provider_config,
) -> tuple[str, dict[str, str], str | None]:
    target_url = dispatcher.build_target_url(route, provider_config)
    auth_headers = await resolve_provider_auth_headers(
        request,
        provider_name=route.provider,
        provider_config=provider_config,
    )
    headers = dispatcher.build_headers(route, auth_headers=auth_headers)
    multipart_headers = {key: value for key, value in headers.items() if key.lower() != "content-type"}
    return target_url, multipart_headers, _route_key_fingerprint(request)


async def _prepare_audio_json_http_request(
    request: Request,
    dispatcher: OperationDispatcher,
    route,
    provider_config,
) -> tuple[str, dict[str, str], str | None]:
    target_url = dispatcher.build_target_url(route, provider_config)
    auth_headers = await resolve_provider_auth_headers(
        request,
        provider_name=route.provider,
        provider_config=provider_config,
    )
    headers = dispatcher.build_headers(route, auth_headers=auth_headers)
    return target_url, headers, _route_key_fingerprint(request)


async def _prepare_audio_voices_http_request(
    request: Request,
    dispatcher: OperationDispatcher,
    route: OperationRoute,
    provider_config,
) -> tuple[str, dict[str, str]]:
    target_path = route.voices_target_path or AUDIO_VOICES_DEFAULT_TARGET_PATH
    target_url = (
        target_path
        if target_path.startswith(("http://", "https://"))
        else f"{provider_config.baseUrl.rstrip('/')}/{target_path.lstrip('/')}"
    )
    auth_headers = await resolve_provider_auth_headers(
        request,
        provider_name=route.provider,
        provider_config=provider_config,
    )
    headers = dispatcher.build_headers(route, auth_headers=auth_headers)
    headers.pop("Content-Type", None)
    headers.pop("content-type", None)
    return target_url, headers


async def _fetch_audio_voices_payload(
    target_url: str,
    headers: dict[str, str],
    http_client: httpx.AsyncClient,
    *,
    retry_count: int,
    retry_delay: float,
) -> dict[str, object]:
    sanitized_target_url = sanitize_target_url_for_log(target_url)
    logger.info("Fetching audio voices from downstream %s", sanitized_target_url)

    total_attempts = retry_count + 1
    attempt_number = 0
    while attempt_number < total_attempts:
        attempt_number += 1
        try:
            response = await http_client.get(target_url, headers=headers)
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            logger.warning(
                "Audio voices downstream request to %s failed with network error: %s",
                sanitized_target_url,
                exc,
                exc_info=True,
            )
            if attempt_number < total_attempts:
                await sleep_before_retry(
                    sanitized_target_url,
                    retry_delay,
                    attempt_number,
                    total_attempts,
                    f"network error {type(exc).__name__}",
                )
                continue
            raise HTTPException(status_code=503, detail="Downstream request failed.") from exc

        logger.info("Audio voices downstream response status %s from %s", response.status_code, sanitized_target_url)
        if response.status_code >= 400:
            detail = extract_downstream_error_detail(response)
            if should_retry_operation_status(response.status_code) and attempt_number < total_attempts:
                await sleep_before_retry(
                    sanitized_target_url,
                    retry_delay,
                    attempt_number,
                    total_attempts,
                    f"retryable downstream status {response.status_code}",
                )
                continue
            raise HTTPException(status_code=503, detail=detail)

        try:
            payload = response.json()
        except ValueError as exc:
            raise HTTPException(status_code=503, detail="Downstream request returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=503, detail="Downstream voices response must be a JSON object.")
        return payload

    raise HTTPException(status_code=503, detail="Downstream request failed after exhausting retries.")


def _normalize_voice_item(item: object, source: str | None = None) -> dict[str, object] | None:
    if isinstance(item, str):
        voice_id = item.strip()
        if not voice_id:
            return None
        voice: dict[str, object] = {"id": voice_id, "name": voice_id}
    elif isinstance(item, dict):
        raw_id = item.get("id") or item.get("voice") or item.get("name")
        if not isinstance(raw_id, str) or not raw_id.strip():
            return None
        voice_id = raw_id.strip()
        raw_name = item.get("name")
        voice = {
            "id": voice_id,
            "name": raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else voice_id,
        }
        for field_name in ("model", "provider", "type", "language", "gender"):
            field_value = item.get(field_name)
            if isinstance(field_value, str) and field_value.strip():
                voice[field_name] = field_value.strip()
    else:
        return None

    if source:
        voice["source"] = source

    return voice


def _voice_matches_model(voice: dict[str, object] | None, model: str | None) -> bool:
    if voice is None or not model:
        return True
    voice_model = voice.get("model")
    return not isinstance(voice_model, str) or voice_model == model


def _merge_voice(voices_by_id: dict[str, dict[str, object]], voice: dict[str, object] | None) -> None:
    if voice is None:
        return

    voice_id = str(voice["id"])
    existing = voices_by_id.get(voice_id)
    if existing is None:
        voices_by_id[voice_id] = voice
        return

    for key, value in voice.items():
        if key == "name" and existing.get("name") != voice_id:
            continue
        existing[key] = value


def _normalize_audio_voices_payload(payload: dict[str, object], model: str | None = None) -> list[dict[str, object]]:
    voices_by_id: dict[str, dict[str, object]] = {}
    raw_voices = payload.get("voices", [])
    model_scoped_catalog = (
        isinstance(raw_voices, list)
        and any(isinstance(item, dict) and isinstance(item.get("model"), str) for item in raw_voices)
    )
    for item in raw_voices if isinstance(raw_voices, list) else []:
        voice = _normalize_voice_item(item)
        if _voice_matches_model(voice, model):
            _merge_voice(voices_by_id, voice)
    for item in payload.get("preset_voices", []) if isinstance(payload.get("preset_voices"), list) else []:
        if model and model_scoped_catalog and isinstance(item, str):
            continue
        voice = _normalize_voice_item(item, "preset")
        if _voice_matches_model(voice, model):
            _merge_voice(voices_by_id, voice)
    for item in payload.get("custom_voices", []) if isinstance(payload.get("custom_voices"), list) else []:
        voice = _normalize_voice_item(item, "custom")
        if _voice_matches_model(voice, model):
            _merge_voice(voices_by_id, voice)

    default_voice = payload.get("default_voice")
    if isinstance(default_voice, str) and default_voice in voices_by_id:
        voices_by_id[default_voice]["default"] = True

    return sorted(voices_by_id.values(), key=lambda voice: str(voice["id"]))


def _allowed_audio_speech_model_names(request: Request) -> list[str]:
    runtime_snapshot = cast("RuntimeSnapshot", request.state.runtime_snapshot)
    operation_rules = runtime_snapshot.config_loader.operation_rules
    audio_speech_rules = operation_rules.get(AUDIO_SPEECH_SECTION, {})
    if not isinstance(audio_speech_rules, dict):
        return []

    model_names = sorted(audio_speech_rules.keys())
    api_key_record = getattr(request.state, "api_key_record", None)
    if api_key_record is not None and api_key_record.allowed_models:
        model_names = [model_name for model_name in model_names if api_key_record.model_allowed(model_name)]
    return model_names


async def _get_audio_voices_for_model(request: Request, requested_model: str) -> list[dict[str, object]]:
    dispatcher, http_client, config_loader_instance, proxy_http_clients = _get_operation_runtime(request)
    route = dispatcher.lookup_route(AUDIO_SPEECH_SECTION, requested_model)
    if route is None:
        raise HTTPException(
            status_code=404,
            detail=f"No audio speech route configured for model '{requested_model}'.",
        )

    if route.voice_input == "manual" or (route.provider == "neuraldeep" and route.target_path == "/music/generate"):
        return []

    provider_config = config_loader_instance.providers_config.get(route.provider)
    if provider_config is None:
        logger.error(
            "Provider '%s' for audio voices route '%s' is missing from providers_config.",
            route.provider,
            requested_model,
        )
        raise HTTPException(
            status_code=500,
            detail="Internal server error: Provider configuration not available.",
        )

    retry_count, retry_delay = normalize_retry_settings(route.retry_count, route.retry_delay)
    target_url, headers = await _prepare_audio_voices_http_request(request, dispatcher, route, provider_config)
    effective_client = proxy_http_clients.get(route.provider, http_client)
    downstream_payload = await _fetch_audio_voices_payload(
        target_url,
        headers,
        effective_client,
        retry_count=retry_count,
        retry_delay=retry_delay,
    )
    return _normalize_audio_voices_payload(downstream_payload, model=route.model)


def _is_json_content_type(content_type: str | None) -> bool:
    if not content_type:
        return False
    normalized_content_type = content_type.lower()
    return "/json" in normalized_content_type or "+json" in normalized_content_type


def _should_try_next_route(exc: HTTPException, route_index: int, routes: list[OperationRoute]) -> bool:
    return (isinstance(exc, DownstreamHTTPException) or exc.status_code == 503) and route_index < len(routes) - 1


def _log_route_fallback(
    label: str,
    requested_model: str,
    route: OperationRoute,
    route_index: int,
    routes: list[OperationRoute],
    exc: HTTPException,
) -> None:
    logger.warning(
        "%s route failed for gateway model '%s'; falling back to next route. "
        "route=%s/%s provider=%s model=%s detail=%s",
        label.capitalize(),
        requested_model,
        route_index + 1,
        len(routes),
        route.provider,
        route.model,
        exc.detail,
    )


def _parse_audio_terminal_observation(
    owner: OperationTerminalOwner,
    payload: Mapping[str, object],
    *,
    gateway_model: str,
    route: OperationRoute,
    duration_ms: int,
    synthesized: bool,
    policy: BillingPolicy | None = None,
) -> OperationTerminalObservation:
    parser = (
        parse_synthesized_operation_observation
        if synthesized
        else parse_upstream_operation_observation
    )
    return parser(
        payload,
        policy=policy or owner.context.policy,
        gateway_model=gateway_model,
        provider=route.provider,
        model=route.model,
        cost_rate_registry=owner.cost_rate_registry,
        operation_cost_calculator_registry=(
            owner.operation_cost_calculator_registry
        ),
        occurred_at=datetime.now(UTC),
        duration_ms=duration_ms,
    )


async def _run_audio_accounting(
    request: Request,
    operation: Callable[[OperationTerminalOwner], Awaitable[object]],
) -> object:
    try:
        owner = take_operation_terminal_owner(request)
    except AccountingError as exc:
        return accounting_error_response(
            request,
            exc,
            use=AccountingHttpUse.ADMISSION,
        )

    try:
        return await operation(owner)
    except AccountingError as exc:
        await release_operation_if_open(owner, primary_error=exc)
        return accounting_error_response(
            request,
            exc,
            use=AccountingHttpUse.ADMISSION,
        )
    except BaseException as exc:
        await release_operation_if_open(owner, primary_error=exc)
        raise


@dataclass(frozen=True, slots=True)
class _AudioRouteResult:
    route: OperationRoute
    status_code: int
    content_type: str | None
    body: object
    is_json: bool
    synthesized: bool


async def _call_multipart_audio_routes(
    request: Request,
    *,
    dispatcher: OperationDispatcher,
    http_client: httpx.AsyncClient,
    config_loader_instance: ConfigLoader,
    proxy_http_clients: Mapping[str, httpx.AsyncClient],
    routes: list[OperationRoute],
    requested_model: str,
    request_payload: dict[str, object],
    upload: ValidatedUpload,
    operation: str,
    label: str,
    event_operation: str | None = None,
    reference: ValidatedUpload | None = None,
) -> _AudioRouteResult:
    files_payload: list[tuple[str, MultipartFilePayload]] = [
        ("source" if reference is not None else "file", upload.as_multipart_file())
    ]
    if reference is not None:
        files_payload.append(("reference", reference.as_multipart_file()))
    logged_operation = event_operation or operation

    for route_index, route in enumerate(routes):
        processing_weight = upload.size + (reference.size if reference is not None else 0)
        if route.request_format == REQUEST_FORMAT_NVIDIA_RIVA_GRPC:
            processing_weight += 2 * settings.audio_decoded_max_bytes
        attempt_started_at = time.monotonic()
        route_fingerprint: str | None = None

        def record_attempt(success: bool, error: BaseException | None = None) -> None:
            record_operation_route_attempt(
                request,
                operation=logged_operation,
                gateway_model=requested_model,
                provider=route.provider,  # noqa: B023  # closure is called only in this iteration
                model=route.model,  # noqa: B023  # closure is called only in this iteration
                success=success,
                error=error,
                started_at=attempt_started_at,  # noqa: B023  # closure is called only in this iteration
                upstream_key_fingerprint=route_fingerprint,  # noqa: B023  # closure is called only in this iteration
                use_request_fingerprint=False,
            )

        async with admit_upload_processing(request, processing_weight):
            try:
                provider_config = config_loader_instance.providers_config.get(route.provider)
                if provider_config is None:
                    logger.error(
                        "Provider '%s' for %s route '%s' is missing from providers_config.",
                        route.provider,
                        label,
                        requested_model,
                    )
                    raise HTTPException(
                        status_code=500,
                        detail="Internal server error: Provider configuration not available.",
                    )

                retry_count, retry_delay = _prepare_audio_request_state(
                    request,
                    dispatcher,
                    route,
                    gateway_model=requested_model,
                    operation=operation,
                )
                route_request_payload = request_payload
                if route.request_format == REQUEST_FORMAT_NVIDIA_RIVA_GRPC:
                    route_request_payload = sanitize_nvidia_riva_request_payload(request_payload)

                route_payload = _build_route_payload(route_request_payload, route)
                if route.request_format == REQUEST_FORMAT_NVIDIA_RIVA_GRPC:
                    provider_api_key = resolve_provider_config_api_key(provider_config)
                    route_fingerprint = fingerprint_api_key(provider_api_key)
                    adapter_response = await transcribe_with_nvidia_riva_grpc(
                        request_payload=route_payload,
                        files_payload=files_payload,
                        provider_name=route.provider,
                        provider_base_url=provider_config.baseUrl,
                        provider_api_key=provider_api_key,
                        route_custom_headers=route.custom_headers,
                        target_path=route.target_path,
                        retry_count=retry_count,
                        retry_delay=retry_delay,
                        decoded_audio_max_bytes=settings.audio_decoded_max_bytes,
                    )
                    result = _AudioRouteResult(
                        route=route,
                        status_code=adapter_response.status_code,
                        content_type=adapter_response.content_type,
                        body=adapter_response.body,
                        is_json=adapter_response.is_json,
                        synthesized=True,
                    )
                else:
                    prepared = await _prepare_audio_http_request(
                        request,
                        dispatcher,
                        route,
                        provider_config,
                    )
                    target_url = prepared[0]
                    headers = prepared[1]
                    if len(prepared) > 2 and isinstance(prepared[2], str):
                        route_fingerprint = prepared[2]
                    effective_client = proxy_http_clients.get(route.provider, http_client)
                    response_body, downstream_status_code, downstream_content_type = (
                        await proxy_multipart_raw_to_downstream(
                            target_url,
                            headers,
                            _flatten_scalar_fields(route_payload),
                            files_payload,
                            effective_client,
                            retry_count=retry_count,
                            retry_delay=retry_delay,
                            timeout=AUDIO_TRANSCRIPTION_DOWNSTREAM_TIMEOUT,
                        )
                    )
                    if reference is not None and (downstream_content_type or '').split(';', 1)[0].strip().lower() != 'audio/mpeg':
                        raise HTTPException(502, 'Expected MP3 from voice conversion provider.')
                    if _is_json_content_type(downstream_content_type):
                        try:
                            parsed_response = json.loads(response_body.decode("utf-8"))
                        except (UnicodeDecodeError, ValueError) as exc:
                            raise HTTPException(
                                status_code=503,
                                detail="Downstream request returned invalid JSON.",
                            ) from exc
                        result = _AudioRouteResult(
                            route=route,
                            status_code=downstream_status_code,
                            content_type=downstream_content_type,
                            body=parsed_response,
                            is_json=True,
                            synthesized=False,
                        )
                    else:
                        result = _AudioRouteResult(
                            route=route,
                            status_code=downstream_status_code,
                            content_type=downstream_content_type,
                            body=response_body,
                            is_json=False,
                            synthesized=True,
                        )
            except HTTPException as exc:
                record_attempt(False, exc)
                if _should_try_next_route(exc, route_index, routes):
                    _log_route_fallback(label, requested_model, route, route_index, routes, exc)
                    continue
                raise
            record_attempt(True)
            return result

    raise HTTPException(
        status_code=503,
        detail=f"{label.capitalize()} request failed after exhausting fallback routes.",
    )


async def _proxy_multipart_audio(
    request: Request,
    owner: OperationTerminalOwner,
    *,
    dispatcher: OperationDispatcher,
    http_client: httpx.AsyncClient,
    config_loader_instance: ConfigLoader,
    proxy_http_clients: Mapping[str, httpx.AsyncClient],
    routes: list[OperationRoute],
    requested_model: str,
    request_payload: dict[str, object],
    upload: ValidatedUpload,
    operation: str = AUDIO_TRANSCRIPTION_OPERATION,
    label: str = "audio transcription",
    reference: ValidatedUpload | None = None,
) -> object:
    request_started_at = time.monotonic()
    result = await _call_multipart_audio_routes(
        request,
        dispatcher=dispatcher,
        http_client=http_client,
        config_loader_instance=config_loader_instance,
        proxy_http_clients=proxy_http_clients,
        routes=routes,
        requested_model=requested_model,
        request_payload=request_payload,
        upload=upload,
        operation=operation,
        label=label,
        reference=reference,
    )
    if result.is_json:
        response = JSONResponse(content=result.body, status_code=result.status_code)
    else:
        response_headers = {"content-type": result.content_type} if result.content_type else None
        response = Response(
            content=result.body,
            status_code=result.status_code,
            headers=response_headers,
        )
    usage_payload = result.body if result.is_json and isinstance(result.body, dict) else {}
    observation = _parse_audio_terminal_observation(
        owner,
        usage_payload if not result.synthesized else {},
        gateway_model=requested_model,
        route=result.route,
        duration_ms=request_duration_ms(request_started_at),
        synthesized=result.synthesized,
    )
    return await finalize_buffered_operation(owner, response, observation)


def _speaker_transcription_config(
    config_loader_instance: ConfigLoader,
    requested_model: str,
) -> dict[str, object] | None:
    section = config_loader_instance.operation_rules.get(AUDIO_SPEAKER_TRANSCRIPTIONS_SECTION, {})
    config = section.get(requested_model) if isinstance(section, dict) else None
    return config if isinstance(config, dict) else None


def _validate_speaker_response_format(request_payload: dict[str, object]) -> str:
    response_format = request_payload.get("response_format") or "json"
    if response_format not in SPEAKER_TRANSCRIPTION_RESPONSE_FORMATS:
        supported_values = ", ".join(sorted(SPEAKER_TRANSCRIPTION_RESPONSE_FORMATS))
        raise HTTPException(
            status_code=400,
            detail=f"Speaker transcription supports only these response_format values: {supported_values}.",
        )
    return str(response_format)


def _child_json_body(result: _AudioRouteResult, label: str) -> dict[str, object]:
    if not result.is_json or not isinstance(result.body, dict) or result.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"{label.capitalize()} model returned an unexpected response (status {result.status_code}).",
        )
    return result.body


@asynccontextmanager
async def _copied_upload(upload: ValidatedUpload) -> AsyncIterator[ValidatedUpload]:
    """Independent file handle so two parallel upstream requests never share one read position."""

    def _copy(target: BinaryIO) -> None:
        upload.file.seek(0)
        shutil.copyfileobj(upload.file, target)
        upload.file.seek(0)
        target.seek(0)

    with tempfile.TemporaryFile() as copy_file:
        await asyncio.to_thread(_copy, copy_file)
        yield dataclasses.replace(upload, file=copy_file)


async def _proxy_audio_speaker_transcription(
    request: Request,
    owner: OperationTerminalOwner,
    *,
    dispatcher: OperationDispatcher,
    http_client: httpx.AsyncClient,
    config_loader_instance: ConfigLoader,
    proxy_http_clients: Mapping[str, httpx.AsyncClient],
    speaker_config: dict[str, object],
    requested_model: str,
    request_payload: dict[str, object],
    response_format: str,
    upload: ValidatedUpload,
) -> object:
    request_started_at = time.monotonic()
    transcription_model = str(speaker_config["transcription_model"])
    diarization_model = str(speaker_config["diarization_model"])
    transcription_routes = dispatcher.lookup_routes(AUDIO_TRANSCRIPTIONS_SECTION, transcription_model)
    diarization_routes = dispatcher.lookup_routes(AUDIO_DIARIZATIONS_SECTION, diarization_model)
    if not transcription_routes or not diarization_routes:
        raise HTTPException(
            status_code=500,
            detail=f"Speaker transcription model '{requested_model}' references a model without routes.",
        )

    transcription_payload = {
        key: value
        for key, value in request_payload.items()
        if key not in {"model", "response_format", "timestamp_granularities", "timestamp_granularities[]"}
    }
    transcription_payload["response_format"] = "verbose_json"
    transcription_payload["timestamp_granularities[]"] = ["segment"]
    shared_kwargs = {
        "dispatcher": dispatcher,
        "http_client": http_client,
        "config_loader_instance": config_loader_instance,
        "proxy_http_clients": proxy_http_clients,
        "requested_model": requested_model,
        "operation": AUDIO_TRANSCRIPTION_OPERATION,
    }

    async with _copied_upload(upload) as diarization_upload:
        try:
            async with asyncio.TaskGroup() as task_group:
                transcription_task = task_group.create_task(
                    _call_multipart_audio_routes(
                        request,
                        routes=transcription_routes,
                        request_payload=transcription_payload,
                        upload=upload,
                        label="audio transcription",
                        **shared_kwargs,
                    )
                )
                diarization_task = task_group.create_task(
                    _call_multipart_audio_routes(
                        request,
                        routes=diarization_routes,
                        request_payload={},
                        upload=diarization_upload,
                        label="audio diarization",
                        event_operation=AUDIO_DIARIZATION_OPERATION,
                        **shared_kwargs,
                    )
                )
        except* HTTPException as group:
            raise group.exceptions[0] from None

    transcription_result = transcription_task.result()
    diarization_result = diarization_task.result()
    transcription_body = _child_json_body(transcription_result, "audio transcription")
    diarization_body = _child_json_body(diarization_result, "audio diarization")
    merged = merge_transcription_with_diarization(transcription_body, diarization_body)
    if response_format == "text":
        response: Response = PlainTextResponse(content=str(merged["text"]))
    else:
        response = JSONResponse(content=merged)
    duration_ms = request_duration_ms(request_started_at)
    transcription = _parse_audio_terminal_observation(
        owner, transcription_body, gateway_model=transcription_model,
        route=transcription_result.route, duration_ms=duration_ms, synthesized=transcription_result.synthesized,
    )
    diarization = _parse_audio_terminal_observation(
        owner, diarization_body, gateway_model=diarization_model,
        route=diarization_result.route, duration_ms=duration_ms, synthesized=diarization_result.synthesized,
        policy=BillingPolicy(operation=AUDIO_DIARIZATION_OPERATION, unit=BillingUnit.OPERATION),
    )
    observation = dataclasses.replace(
        transcription, gateway_model=requested_model, components=(transcription.as_component(), diarization.as_component()),
    )
    return await finalize_buffered_operation(owner, response, observation)


@router.post("/audio/transcriptions")
async def create_audio_transcription(request: Request):
    async with _parse_audio_transcription_request(request) as (
        requested_model,
        request_payload,
        upload,
    ):
        enforce_virtual_key_access(request, requested_model)

        dispatcher, http_client, config_loader_instance, proxy_http_clients = _get_operation_runtime(request)
        routes = dispatcher.lookup_routes(AUDIO_TRANSCRIPTIONS_SECTION, requested_model)
        if routes:
            operation = partial(
                _proxy_multipart_audio,
                request,
                dispatcher=dispatcher,
                http_client=http_client,
                config_loader_instance=config_loader_instance,
                proxy_http_clients=proxy_http_clients,
                routes=routes,
                requested_model=requested_model,
                request_payload=request_payload,
                upload=upload,
            )
            return await _run_audio_accounting(request, operation)

        speaker_config = _speaker_transcription_config(config_loader_instance, requested_model)
        if speaker_config is None:
            raise HTTPException(
                status_code=404,
                detail=f"No audio transcription route configured for model '{requested_model}'.",
            )

        operation = partial(
            _proxy_audio_speaker_transcription,
            request,
            dispatcher=dispatcher,
            http_client=http_client,
            config_loader_instance=config_loader_instance,
            proxy_http_clients=proxy_http_clients,
            speaker_config=speaker_config,
            requested_model=requested_model,
            request_payload=request_payload,
            response_format=_validate_speaker_response_format(request_payload),
            upload=upload,
        )
        return await _run_audio_accounting(request, operation)


@router.post("/audio/diarize")
async def create_audio_diarization(request: Request):
    async with _parse_audio_transcription_request(
        request,
        endpoint_label="Audio diarization",
        operation_label="Audio diarization",
    ) as (
        requested_model,
        request_payload,
        upload,
    ):
        enforce_virtual_key_access(request, requested_model)

        dispatcher, http_client, config_loader_instance, proxy_http_clients = _get_operation_runtime(request)
        routes = dispatcher.lookup_routes(AUDIO_DIARIZATIONS_SECTION, requested_model)
        if not routes:
            raise HTTPException(
                status_code=404,
                detail=f"No audio diarization route configured for model '{requested_model}'.",
            )

        operation = partial(
            _proxy_multipart_audio,
            request,
            dispatcher=dispatcher,
            http_client=http_client,
            config_loader_instance=config_loader_instance,
            proxy_http_clients=proxy_http_clients,
            routes=routes,
            requested_model=requested_model,
            request_payload=request_payload,
            upload=upload,
            operation=AUDIO_DIARIZATION_OPERATION,
            label="audio diarization",
        )
        return await _run_audio_accounting(request, operation)


@router.post("/audio/voice-conversions")
async def create_audio_voice_conversion(request: Request):
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(400, "Expected multipart/form-data.")
    limit = 24 * 1024**2
    length = request.headers.get("content-length")
    if length and (not length.isdecimal() or len(length) > 10 or int(length) > limit):
        raise HTTPException(413, "Maximum request size is 24 MiB.")
    async with request.form(max_files=2, max_fields=3, max_part_size=MULTIPART_MAX_SCALAR_PART_BYTES) as form:
        fields: dict[str, object] = {}
        files: dict[str, ValidatedUpload] = {}
        for key, value in form.multi_items():
            if key in fields or key in files:
                raise HTTPException(400, "Duplicate form field.")
            if isinstance(value, StarletteUploadFile) and key in {"source", "reference"}:
                files[key] = await _validate_upload(value)
            elif isinstance(value, str) and key in {"model", "output_format"}:
                fields[key] = value
            else:
                raise HTTPException(400, "Unsupported voice conversion field.")
        model = fields.get("model")
        if not isinstance(model, str) or not model or len(files) != 2:
            raise HTTPException(400, "Required: model, source and reference.")
        if sum(item.size for item in files.values()) > limit:
            raise HTTPException(413, "Maximum request size is 24 MiB.")
        if fields.get("output_format", "mp3") != "mp3":
            raise HTTPException(422, "Voice conversion supports MP3 output only.")
        enforce_virtual_key_access(request, model)
        dispatcher, client, loader, proxies = _get_operation_runtime(request)
        routes = dispatcher.lookup_routes("audio_voice_conversions", model)
        if not routes:
            raise HTTPException(404, "No voice conversion route configured for this model.")
        operation = partial(
            _proxy_multipart_audio, request, dispatcher=dispatcher, http_client=client,
            config_loader_instance=loader, proxy_http_clients=proxies, routes=routes,
            requested_model=model, request_payload=fields, upload=files["source"],
            reference=files["reference"], operation="audio_voice_conversion", label="audio voice conversion",
        )
        return await _run_audio_accounting(request, operation)


@router.get("/audio/voices")
async def list_audio_voices(request: Request, model: str | None = None):
    requested_model = model.strip() if isinstance(model, str) else None
    if requested_model:
        enforce_virtual_key_access(request, requested_model)
        return JSONResponse(
            content={
                "object": "audio.voice_list",
                "model": requested_model,
                "data": await _get_audio_voices_for_model(request, requested_model),
            }
        )

    voice_catalog: dict[str, list[dict[str, object]]] = {}
    for model_name in _allowed_audio_speech_model_names(request):
        voice_catalog[model_name] = await _get_audio_voices_for_model(request, model_name)

    return JSONResponse(content={"object": "audio.voice_catalog", "data": voice_catalog})


async def _proxy_audio_speech(
    request: Request,
    owner: OperationTerminalOwner,
    *,
    dispatcher: OperationDispatcher,
    http_client: httpx.AsyncClient,
    config_loader_instance: ConfigLoader,
    proxy_http_clients: Mapping[str, httpx.AsyncClient],
    route: OperationRoute,
    requested_model: str,
    request_payload: dict[str, object],
    fallback_routes: list[OperationRoute] | None = None,
) -> object:
    request_started_at = time.monotonic()
    routes = [route, *(fallback_routes or [])]
    rejected_components = []
    for route_index, route in enumerate(routes):
        attempt_started_at = time.monotonic()
        route_fingerprint: str | None = None
        completed_usage: dict = {}
        try:
            provider_config = config_loader_instance.providers_config.get(route.provider)
            if provider_config is None:
                logger.error(
                    "Provider '%s' for audio speech route '%s' is missing from providers_config.",
                    route.provider,
                    requested_model,
                )
                raise HTTPException(
                    status_code=500,
                    detail="Internal server error: Provider configuration not available.",
                )

            retry_count, retry_delay = _prepare_audio_request_state(
                request,
                dispatcher,
                route,
                gateway_model=requested_model,
                operation=AUDIO_SPEECH_OPERATION,
            )
            route_payload = _build_speech_route_payload(request_payload, route)
            if route.model == "sa3-medium":
                route_payload = {
                    "model": route.model,
                    "input": route_payload["input"],
                    "seconds": route_payload.get("audio_duration", route_payload.get("seconds", 30)),
                    "response_format": route_payload.get("response_format", "mp3"),
                }
            prepared = await _prepare_audio_json_http_request(
                request,
                dispatcher,
                route,
                provider_config,
            )
            target_url = prepared[0]
            headers = prepared[1]
            if len(prepared) > 2 and isinstance(prepared[2], str):
                route_fingerprint = prepared[2]
            effective_client = proxy_http_clients.get(route.provider, http_client)
            speech_proxy = (
                generate_neuraldeep_music
                if route.provider == "neuraldeep" and route.target_path == "/music/generate"
                else proxy_json_raw_to_downstream
            )
            proxy_options = {"retry_count": retry_count, "retry_delay": retry_delay}
            if speech_proxy is generate_neuraldeep_music:
                proxy_options.update(
                    routing_state=cast("AppServices", request.app.state.services).upstream_routing_state,
                    key_fingerprint=route_fingerprint,
                    completed_usage=completed_usage,
                )
            response_body, downstream_status_code, downstream_content_type = (
                await speech_proxy(
                    target_url,
                    headers,
                    route_payload,
                    effective_client,
                    **proxy_options,
                )
            )
        except HTTPException as exc:
            rejected = None
            if completed_usage:
                try:
                    rejected = _parse_audio_terminal_observation(
                        owner, completed_usage, gateway_model=requested_model, route=route,
                        duration_ms=request_duration_ms(attempt_started_at), synthesized=False,
                    )
                except AccountingError:
                    logger.warning("Could not determine the cost of rejected music from %s/%s.", route.provider, route.model)
            cost_usd = rejected.usage.cost if rejected is not None and not rejected.usage.cost_unavailable else None
            record_operation_route_attempt(
                request,
                operation=AUDIO_SPEECH_OPERATION,
                gateway_model=requested_model,
                provider=route.provider,
                model=route.model,
                success=False,
                error=exc,
                started_at=attempt_started_at,
                upstream_key_fingerprint=route_fingerprint,
                use_request_fingerprint=False,
                cost_usd=cost_usd,
            )
            if route_index + 1 < len(routes) and exc.status_code in {502, 503, 504}:
                if rejected is not None:
                    rejected_components.append(rejected.as_component())
                logger.warning(
                    "Music route %s/%s failed with HTTP %s; trying the next configured route.",
                    route.provider, route.model, exc.status_code,
                )
                continue
            raise
        break
    record_operation_route_attempt(
        request,
        operation=AUDIO_SPEECH_OPERATION,
        gateway_model=requested_model,
        provider=route.provider,
        model=route.model,
        success=True,
        started_at=attempt_started_at,
        upstream_key_fingerprint=route_fingerprint,
        use_request_fingerprint=False,
    )

    response_headers = {"content-type": downstream_content_type or "audio/mpeg"}
    response = Response(
        content=response_body,
        status_code=downstream_status_code,
        headers=response_headers,
    )
    if not completed_usage and _is_json_content_type(downstream_content_type):
        try:
            payload = json.loads(response_body)
        except (ValueError, UnicodeError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
            completed_usage = {"usage": payload["usage"]}
    observation = _parse_audio_terminal_observation(
        owner,
        completed_usage,
        gateway_model=requested_model,
        route=route,
        duration_ms=request_duration_ms(request_started_at),
        synthesized=not completed_usage,
    )
    return await finalize_buffered_operation(
        owner, response, observation.with_rejected_attempts(rejected_components)
    )


@router.post("/audio/speech")
async def create_audio_speech(request: Request):
    requested_model, request_payload = await _parse_audio_speech_request(request)

    enforce_virtual_key_access(request, requested_model)

    dispatcher, http_client, config_loader_instance, proxy_http_clients = _get_operation_runtime(request)
    route = dispatcher.lookup_route(AUDIO_SPEECH_SECTION, requested_model)
    if route is None:
        raise HTTPException(
            status_code=404,
            detail=f"No audio speech route configured for model '{requested_model}'.",
        )

    fallback_routes = (
        dispatcher.lookup_routes(AUDIO_SPEECH_SECTION, requested_model)[1:]
        if route.provider == "neuraldeep" and route.target_path == "/music/generate"
        else []
    )
    operation = partial(
        _proxy_audio_speech,
        request,
        dispatcher=dispatcher,
        http_client=http_client,
        config_loader_instance=config_loader_instance,
        proxy_http_clients=proxy_http_clients,
        route=route,
        fallback_routes=fallback_routes,
        requested_model=requested_model,
        request_payload=request_payload,
    )
    return await _run_audio_accounting(request, operation)
