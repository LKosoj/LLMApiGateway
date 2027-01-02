import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, UTC
from functools import partial
from typing import TYPE_CHECKING, cast

import httpx
from fastapi import APIRouter, HTTPException, Request, UploadFile
from starlette.datastructures import UploadFile as StarletteUploadFile

from ..accounting_http import AccountingHttpUse, accounting_error_response
from ...config.loader import ConfigLoader, OperationRoute
from ...config.settings import IMAGE_UPLOAD_MAX_PARTS, settings
from ...services.access_control import enforce_virtual_key_access
from ...services.accounting import AccountingError
from ...services.operation_accounting import (
    OperationTerminalObservation,
    parse_upstream_operation_observation,
)
from ...services.provider_auth import resolve_provider_auth_headers
from ...services.request_handler import OperationDispatcher, normalize_retry_settings
from .image_adapters import (
    ImageDownstreamResponseError,
    ImageRouteConfigError,
    build_downstream_image_request,
    estimate_image_request_processing_weight,
    normalize_downstream_image_response,
)
from .image_dimensions import (
    image_dimensions_match,
    inline_image_urls,
    requested_image_dimensions,
    resize_images_to_dimensions,
)
from .operation_fallback_log import (
    clear_route_key_fingerprint,
    record_operation_route_attempt,
)
from .operation_proxy import (
    DownstreamHTTPException,
    json_response,
    proxy_json_to_downstream,
    proxy_multipart_to_downstream,
    read_json_request_body,
    request_duration_ms,
)
from .operation_accounting import (
    OperationTerminalOwner,
    finalize_buffered_operation,
    release_operation_if_open,
    take_operation_terminal_owner,
)
from .operation_runtime import (
    ValidatedUpload,
    admit_upload_processing,
    run_owned_blocking,
    validate_upload_limited,
    validate_upload_total,
)

if TYPE_CHECKING:
    from ...services.runtime_config import AppServices, RuntimeSnapshot

logger = logging.getLogger(__name__)

router = APIRouter()
IMAGE_GENERATIONS_SECTION = "images_generations"
IMAGE_EDITS_SECTION = "images_edits"
IMAGE_GENERATION_OPERATION = "images_generation"
IMAGE_EDIT_OPERATION = "images_edit"
IMAGE_FALLBACK_STATUS_CODES = frozenset({413, 503})
TRUTHY_FORM_VALUES = frozenset({"1", "on", "true", "yes"})
IMAGE_FORM_MAX_FILES = IMAGE_UPLOAD_MAX_PARTS
IMAGE_FORM_MAX_FIELDS = 64
IMAGE_FORM_MAX_PART_SIZE = 64 * 1024
IMAGE_FORM_MAX_IMAGES = 16


class ImageSizeMismatchError(HTTPException):
    """The provider exhausted its attempts to return the requested image size."""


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


def _should_try_next_image_route(exc: HTTPException, route_index: int, routes: list[OperationRoute]) -> bool:
    return route_index < len(routes) - 1 and (
        isinstance(exc, (DownstreamHTTPException, ImageSizeMismatchError))
        or exc.status_code in IMAGE_FALLBACK_STATUS_CODES
    )


def _log_image_route_fallback(
    operation_label: str,
    requested_model: str,
    route: OperationRoute,
    route_index: int,
    routes: list[OperationRoute],
    exc: HTTPException,
) -> None:
    logger.warning(
        "%s route failed for gateway model '%s'; falling back to next route. "
        "route=%s/%s provider=%s model=%s detail=%s",
        operation_label,
        requested_model,
        route_index + 1,
        len(routes),
        route.provider,
        route.model,
        exc.detail,
    )


def _require_model(payload: dict) -> str:
    requested_model = payload.get("model")
    if not isinstance(requested_model, str) or not requested_model.strip():
        raise HTTPException(status_code=400, detail="Missing 'model' in request body")
    return requested_model


def _ensure_stream_not_requested(payload: dict) -> None:
    if payload.get("stream"):
        raise HTTPException(status_code=400, detail="Image streaming is not supported.")


def _validate_generation_body(payload: dict) -> str:
    requested_model = _require_model(payload)
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(status_code=400, detail="Missing 'prompt' in request body")
    _ensure_stream_not_requested(payload)
    return requested_model


def _validate_edit_json_body(payload: dict) -> str:
    requested_model = _require_model(payload)
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(status_code=400, detail="Missing 'prompt' in request body")

    images = payload.get("images")
    if not isinstance(images, list) or not images:
        raise HTTPException(status_code=400, detail="Missing or invalid 'images' in request body")

    _ensure_stream_not_requested(payload)
    return requested_model


def _parse_form_field_value(value: object) -> object:
    if isinstance(value, str):
        normalized_value = value.strip()
        return normalized_value
    return value


def _is_truthy_form_value(value: object) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() in TRUTHY_FORM_VALUES
    return False


async def _validate_image_upload(
    value: UploadFile | StarletteUploadFile,
) -> ValidatedUpload:
    return await validate_upload_limited(
        value,
        default_filename="upload.bin",
        kind="image",
        max_bytes=settings.image_upload_max_file_bytes,
    )


@asynccontextmanager
async def _parse_multipart_edit_request(
    request: Request,
) -> AsyncIterator[tuple[str, dict[str, object]]]:
    scalar_fields: dict[str, object] = {}
    images: list[ValidatedUpload] = []
    mask: ValidatedUpload | None = None

    async with request.form(
        max_files=IMAGE_FORM_MAX_FILES,
        max_fields=IMAGE_FORM_MAX_FIELDS,
        max_part_size=IMAGE_FORM_MAX_PART_SIZE,
    ) as form:
        for key, value in form.multi_items():
            if isinstance(value, (UploadFile, StarletteUploadFile)):
                if key not in {"image", "image[]", "mask"}:
                    raise HTTPException(status_code=400, detail=f"Unsupported multipart file field '{key}'.")

                if key in {"image", "image[]"}:
                    if len(images) >= IMAGE_FORM_MAX_IMAGES:
                        raise HTTPException(
                            status_code=400,
                            detail="At most sixteen image files are supported in request body.",
                        )
                    images.append(await _validate_image_upload(value))
                else:
                    if mask is not None:
                        raise HTTPException(status_code=400, detail="Only one 'mask' file is supported in request body.")
                    mask = await _validate_image_upload(value)
                continue

            scalar_fields[key] = _parse_form_field_value(value)

        requested_model = scalar_fields.get("model")
        if not isinstance(requested_model, str) or not requested_model:
            raise HTTPException(status_code=400, detail="Missing 'model' in request body")

        prompt = scalar_fields.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise HTTPException(status_code=400, detail="Missing 'prompt' in request body")

        if _is_truthy_form_value(scalar_fields.get("stream")):
            raise HTTPException(status_code=400, detail="Image streaming is not supported.")

        if not images:
            raise HTTPException(status_code=400, detail="Missing image file in request body")

        uploads = [*images]
        if mask is not None:
            uploads.append(mask)
        validate_upload_total(
            uploads,
            max_bytes=settings.image_upload_max_total_bytes,
        )

        normalized_payload = dict(scalar_fields)
        normalized_payload["images"] = images
        if mask is not None:
            normalized_payload["mask"] = mask

        yield requested_model, normalized_payload


async def _prepare_route_request(
    request: Request,
    dispatcher: OperationDispatcher,
    route,
    provider_config,
    *,
    gateway_model: str,
    operation_name: str,
) -> tuple[str, dict, tuple[int, float]]:
    target_url = dispatcher.build_target_url(route, provider_config)
    auth_headers = await resolve_provider_auth_headers(
        request,
        provider_name=route.provider,
        provider_config=provider_config,
    )
    headers = dispatcher.build_headers(route, auth_headers=auth_headers)
    retry_settings = normalize_retry_settings(route.retry_count, route.retry_delay)

    request.state.llmgateway_gateway_model = gateway_model
    dispatcher.set_request_state(
        request=request,
        operation=operation_name,
        route=route,
        provider_name=route.provider,
        provider_model=route.model,
    )
    return target_url, headers, retry_settings


async def _execute_prepared_request(
    prepared_request,
    *,
    target_url: str,
    headers: dict[str, str],
    http_client: httpx.AsyncClient,
    retry_count: int,
    retry_delay: float,
) -> tuple[dict, int]:
    if prepared_request.transport == "multipart":
        multipart_headers = {key: value for key, value in headers.items() if key.lower() != "content-type"}
        return await proxy_multipart_to_downstream(
            target_url,
            multipart_headers,
            prepared_request.multipart_data or [],
            prepared_request.multipart_files or [],
            http_client,
            retry_count=retry_count,
            retry_delay=retry_delay,
        )

    return await proxy_json_to_downstream(
        target_url,
        headers,
        prepared_request.json_payload or {},
        http_client,
        retry_count=retry_count,
        retry_delay=retry_delay,
    )


def _parse_image_terminal_observation(
    owner: OperationTerminalOwner,
    payload: Mapping[str, object],
    *,
    gateway_model: str,
    route: OperationRoute,
    duration_ms: int,
) -> OperationTerminalObservation:
    return parse_upstream_operation_observation(
        payload,
        policy=owner.context.policy,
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


async def _run_image_accounting(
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


def _describe_image_request(payload: Mapping[str, object]) -> dict[str, object]:
    """Поля запроса без текста промпта и содержимого картинок."""
    described: dict[str, object] = {}
    for key, value in payload.items():
        if key == "prompt" and isinstance(value, str):
            described[key] = f"str({len(value)})"
        elif key in {"images", "image"} and isinstance(value, list):
            described[key] = f"files({len(value)})"
        elif key == "mask":
            described[key] = "file"
        elif isinstance(value, (str, int, float, bool)) or value is None:
            described[key] = value
        else:
            described[key] = type(value).__name__
    return described


def _describe_json_shape(value: object, depth: int = 0) -> object:
    """Структура ответа: ключи и типы, строки заменяются длиной."""
    if depth > 4:
        return type(value).__name__
    if isinstance(value, Mapping):
        return {str(key): _describe_json_shape(item, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_describe_json_shape(item, depth + 1) for item in value[:3]] + (
            [f"...{len(value) - 3} more"] if len(value) > 3 else []
        )
    if isinstance(value, str):
        return f"str({len(value)})"
    return value


async def _proxy_image_with_fallback(
    request: Request,
    owner: OperationTerminalOwner,
    *,
    dispatcher: OperationDispatcher,
    config_loader_instance: ConfigLoader,
    proxy_http_clients: Mapping[str, httpx.AsyncClient],
    http_client: httpx.AsyncClient,
    routes: list[OperationRoute],
    requested_model: str,
    request_payload: dict[str, object],
    operation_section: str,
    operation_name: str,
    operation_label: str,
    source_transport: str,
) -> object:
    expected_dimensions = requested_image_dimensions(request_payload)
    gif_requested = str(request_payload.get("output_format", "")).strip().lower() == "gif"
    request_started_at = time.monotonic()
    rejected_components = []

    for route_index, route in enumerate(routes):
        clear_route_key_fingerprint(request)
        attempt_started_at = time.monotonic()
        rejected_cost = None
        route_error_recorded = False

        def record_rejected_image(payload: Mapping[str, object]) -> None:
            nonlocal rejected_cost
            rejected_cost = None
            try:
                observation = _parse_image_terminal_observation(
                    owner, payload, gateway_model=requested_model, route=route,  # noqa: B023  # closure is called only in this iteration
                    duration_ms=request_duration_ms(attempt_started_at),  # noqa: B023  # closure is called only in this iteration
                )
            except AccountingError:
                return
            rejected_components.append(observation.as_component())
            if not observation.usage.cost_unavailable:
                rejected_cost = observation.usage.cost

        def record_attempt(success: bool, error: BaseException | None = None) -> None:
            record_operation_route_attempt(
                request,
                operation=operation_name,
                gateway_model=requested_model,
                provider=route.provider,  # noqa: B023  # closure is called only in this iteration
                model=route.model,  # noqa: B023  # closure is called only in this iteration
                success=success,
                error=error,
                cost_usd=None if success else rejected_cost,  # noqa: B023
                started_at=attempt_started_at,  # noqa: B023  # closure is called only in this iteration
            )

        try:
            provider_config = config_loader_instance.providers_config.get(route.provider)
            if provider_config is None:
                logger.error(
                    "Provider '%s' for %s route '%s' is missing from providers_config.",
                    route.provider,
                    operation_label.lower(),
                    requested_model,
                )
                raise HTTPException(
                    status_code=500,
                    detail="Internal server error: Provider configuration not available.",
                )

            target_url, headers, (retry_count, retry_delay) = await _prepare_route_request(
                request,
                dispatcher,
                route,
                provider_config,
                gateway_model=requested_model,
                operation_name=operation_name,
            )
        except HTTPException as exc:
            record_attempt(False, exc)
            if _should_try_next_image_route(exc, route_index, routes):
                _log_image_route_fallback(
                    operation_label,
                    requested_model,
                    route,
                    route_index,
                    routes,
                    exc,
                )
                continue
            raise

        processing_weight = estimate_image_request_processing_weight(
            request_payload,
            route,
            operation_section,
            source_transport=source_transport,
        )
        route_error: HTTPException | None = None
        admission_context = (
            admit_upload_processing(request, processing_weight)
            if processing_weight is not None
            else nullcontext()
        )

        async with admission_context:
            try:
                prepared_request = await run_owned_blocking(
                    build_downstream_image_request,
                    request_payload,
                    route,
                    operation_section,
                    source_transport=source_transport,
                )
            except ImageRouteConfigError as exc:
                logger.error(
                    "Invalid %s route configuration for '%s': %s",
                    operation_label.lower(),
                    requested_model,
                    exc,
                    exc_info=True,
                )
                config_error = HTTPException(
                    status_code=500,
                    detail="Internal server error: Invalid image route configuration.",
                )
                record_attempt(False, config_error)
                raise config_error from exc

            effective_client = proxy_http_clients.get(route.provider, http_client)
            try:
                last_actual_sizes: list[tuple[int, int]] = []
                matched_actual_sizes: list[tuple[int, int]] = []
                for size_attempt in range(3):
                    if size_attempt:
                        attempt_started_at = time.monotonic()
                    rejected_cost = None
                    downstream_json, downstream_status_code = await _execute_prepared_request(
                        prepared_request,
                        target_url=target_url,
                        headers=headers,
                        http_client=effective_client,
                        retry_count=retry_count,
                        retry_delay=retry_delay,
                    )
                    logger.info(
                        "%s downstream response shape | model=%s provider=%s | request=%s | response=%s",
                        operation_label,
                        requested_model,
                        route.provider,
                        _describe_image_request(request_payload),
                        _describe_json_shape(downstream_json),
                    )
                    try:
                        response_payload = normalize_downstream_image_response(
                            downstream_json,
                            route,
                            request_payload,
                        )
                        if str(request_payload.get("response_format") or "").strip() != "url":
                            response_payload = await inline_image_urls(
                                response_payload,
                                effective_client,
                                use_proxy_client=route.provider in proxy_http_clients,
                            )
                    except ImageRouteConfigError as exc:
                        logger.error(
                            "Invalid %s response mapping for '%s': %s",
                            operation_label.lower(),
                            requested_model,
                            exc,
                            exc_info=True,
                        )
                        raise HTTPException(
                            status_code=500,
                            detail="Internal server error: Invalid image route configuration.",
                        ) from exc
                    except ImageDownstreamResponseError as exc:
                        record_rejected_image(downstream_json)
                        raise HTTPException(
                            status_code=503,
                            detail=f"Invalid downstream image response: {exc}",
                        ) from exc
                    actual_sizes: list[tuple[int, int]] = []
                    if expected_dimensions is None or await image_dimensions_match(
                        response_payload,
                        expected_dimensions,
                        effective_client,
                        gif_requested=gif_requested,
                        use_proxy_client=route.provider in proxy_http_clients,
                        actual_sizes=actual_sizes,
                    ):
                        matched_actual_sizes = actual_sizes
                        break
                    last_actual_sizes = actual_sizes
                    actual_desc = ", ".join(f"{w}x{h}" for w, h in actual_sizes)
                    actual_suffix = f" ({actual_desc})" if actual_desc else ""
                    record_rejected_image(downstream_json)
                    size_error = ImageSizeMismatchError(
                        status_code=502,
                        detail=f"Returned image size{actual_suffix} does not match {request_payload['size']}.",
                    )
                    record_attempt(False, size_error)
                    route_error_recorded = size_attempt == 2
                    logger.warning(
                        "%s returned images with size %s, different from %sx%s; attempt=%s/3 provider=%s model=%s",
                        operation_label,
                        actual_desc or "unknown",
                        *expected_dimensions,
                        size_attempt + 1,
                        route.provider,
                        route.model,
                    )
                else:
                    last_actual_desc = ", ".join(f"{w}x{h}" for w, h in last_actual_sizes)
                    last_actual_suffix = f" ({last_actual_desc})" if last_actual_desc else ""
                    raise ImageSizeMismatchError(
                        status_code=502,
                        detail=f"Returned image size{last_actual_suffix} does not match {request_payload['size']} after 3 attempts.",
                    )
            except HTTPException as exc:
                route_error = exc
            else:
                if expected_dimensions is not None and any(
                    size != expected_dimensions for size in matched_actual_sizes
                ):
                    resized_from: list[tuple[int, int]] = []
                    response_payload = await resize_images_to_dimensions(
                        response_payload,
                        expected_dimensions,
                        gif_requested=gif_requested,
                        resized_from=resized_from,
                    )
                    if resized_from:
                        resized_desc = ", ".join(f"{w}x{h}" for w, h in resized_from)
                        logger.info(
                            "%s resized images %s -> %sx%s; provider=%s model=%s",
                            operation_label,
                            resized_desc,
                            *expected_dimensions,
                            route.provider,
                            route.model,
                        )
                response = json_response(response_payload, downstream_status_code)
                observation = _parse_image_terminal_observation(
                    owner, downstream_json, gateway_model=requested_model, route=route,
                    duration_ms=request_duration_ms(request_started_at),
                )
                observation = observation.with_rejected_attempts(rejected_components)
                record_attempt(True)
                return await finalize_buffered_operation(owner, response, observation)

        if route_error is None:
            raise RuntimeError("image route ended without a response or error")
        if not route_error_recorded:
            record_attempt(False, route_error)
        if _should_try_next_image_route(route_error, route_index, routes):
            _log_image_route_fallback(
                operation_label,
                requested_model,
                route,
                route_index,
                routes,
                route_error,
            )
            continue
        raise route_error

    raise HTTPException(
        status_code=503,
        detail=f"{operation_label} request failed after exhausting fallback routes.",
    )


async def _proxy_images_generation(request: Request, route_path: str) -> object:
    request_body_json = await read_json_request_body(request, route_path)
    requested_model = _validate_generation_body(request_body_json)

    enforce_virtual_key_access(request, requested_model)

    dispatcher, http_client, config_loader_instance, proxy_http_clients = _get_operation_runtime(request)
    routes = dispatcher.lookup_routes(IMAGE_GENERATIONS_SECTION, requested_model)
    if not routes:
        raise HTTPException(status_code=404, detail=f"No image generation route configured for model '{requested_model}'.")

    operation = partial(
        _proxy_image_with_fallback,
        request,
        dispatcher=dispatcher,
        config_loader_instance=config_loader_instance,
        proxy_http_clients=proxy_http_clients,
        http_client=http_client,
        routes=routes,
        requested_model=requested_model,
        request_payload=request_body_json,
        operation_section=IMAGE_GENERATIONS_SECTION,
        operation_name=IMAGE_GENERATION_OPERATION,
        operation_label="Image generation",
        source_transport="json",
    )
    return await _run_image_accounting(request, operation)


@router.post("/images/generations")
async def create_images_generation(request: Request):
    return await _proxy_images_generation(request, "images generation endpoint")


@router.post("/images")
async def create_images(request: Request):
    return await _proxy_images_generation(request, "images endpoint")


async def _proxy_images_edit_payload(
    request: Request,
    requested_model: str,
    request_payload: dict[str, object],
    *,
    source_transport: str,
) -> object:
    dispatcher, http_client, config_loader_instance, proxy_http_clients = _get_operation_runtime(request)
    enforce_virtual_key_access(request, requested_model)

    routes = dispatcher.lookup_routes(IMAGE_EDITS_SECTION, requested_model)
    if not routes:
        raise HTTPException(status_code=404, detail=f"No image edit route configured for model '{requested_model}'.")

    operation = partial(
        _proxy_image_with_fallback,
        request,
        dispatcher=dispatcher,
        config_loader_instance=config_loader_instance,
        proxy_http_clients=proxy_http_clients,
        http_client=http_client,
        routes=routes,
        requested_model=requested_model,
        request_payload=request_payload,
        operation_section=IMAGE_EDITS_SECTION,
        operation_name=IMAGE_EDIT_OPERATION,
        operation_label="Image edit",
        source_transport=source_transport,
    )
    return await _run_image_accounting(request, operation)


@router.post("/images/edits")
async def create_images_edit(request: Request):
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in content_type:
        async with _parse_multipart_edit_request(request) as (
            requested_model,
            request_payload,
        ):
            return await _proxy_images_edit_payload(
                request,
                requested_model,
                request_payload,
                source_transport="multipart",
            )

    request_body_json = await read_json_request_body(request, "images edit endpoint")
    requested_model = _validate_edit_json_body(request_body_json)
    return await _proxy_images_edit_payload(
        request,
        requested_model,
        request_body_json,
        source_transport="json",
    )
