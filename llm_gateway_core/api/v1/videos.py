"""RouterAI-compatible asynchronous video creation, polling and download."""

import logging
import time
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from ...config.schemas import OperationRoute
from ...db.job_status import observe_job_status
from ...db.video_jobs_db import VideoJobsDB
from ...services.access_control import enforce_virtual_key_access
from ...services.active_requests import get_active_requests_registry
from ...services.accounting import AccountingError
from ...services.operation_accounting import (
    OperationEventProvenance,
    parse_upstream_operation_observation,
    resolve_provider_usage_cost,
)
from ...services.provider_auth import resolve_provider_auth_headers
from ...services.runtime_config import AppServices, RuntimeSnapshot
from ...utils.usage_tracking import extract_request_x_title, get_provider_cost_currency
from ..accounting_http import AccountingHttpUse, accounting_error_response
from .operation_accounting import (
    finalize_buffered_operation,
    release_operation,
    release_operation_if_open,
    take_operation_terminal_owner,
)
from .operation_fallback_log import clear_route_key_fingerprint, record_operation_route_attempt
from .video_adapters import VideoRequest, build_video_payload, video_cost_details

logger = logging.getLogger(__name__)
router = APIRouter()
SECTION = "videos_generations"
OPERATION = "video_generation"
# Other responses can describe uncertain acceptance, especially 409/429/5xx.
CREATE_REFUSAL_STATUSES = frozenset({400, 401, 402, 403, 404, 413, 415, 422})
# Any other status means the provider is still working on the task.
TERMINAL_TASK_STATUSES = frozenset({"completed", "failed", "cancelled", "canceled", "expired"})
SUCCESS_TASK_STATUSES = frozenset({"completed"})


def _owner(request: Request) -> str:
    key_id = getattr(request.state, "api_key_id", None)
    return "master" if key_id is None else f"key:{key_id}"


def _store(request: Request) -> VideoJobsDB:
    return cast(AppServices, request.app.state.services).video_jobs_db


async def _connection(request: Request, route: OperationRoute, gateway_model: str):
    services = cast(AppServices, request.app.state.services)
    snapshot = cast(RuntimeSnapshot, request.state.runtime_snapshot)
    provider = snapshot.config_loader.providers_config.get(route.provider)
    if provider is None:
        raise HTTPException(503, "Video provider configuration is unavailable")
    request.state.llmgateway_gateway_model = gateway_model
    snapshot.operation_dispatcher.set_request_state(
        request=request, operation=OPERATION, route=route,
        provider_name=route.provider, provider_model=route.model,
    )
    clear_route_key_fingerprint(request)
    auth_headers = await resolve_provider_auth_headers(
        request, provider_name=route.provider, provider_config=provider,
    )
    headers = snapshot.operation_dispatcher.build_headers(route, auth_headers=auth_headers)
    url = snapshot.operation_dispatcher.build_target_url(route, provider).rstrip("/")
    client = snapshot.proxy_http_clients.get(route.provider, services.http_client)
    return url, headers, client


def _task_payload(response: httpx.Response) -> dict:
    try:
        payload = response.json()
    except ValueError as exc:
        raise HTTPException(502, "Video provider returned invalid JSON; task creation may have succeeded") from exc
    if not isinstance(payload, dict):
        raise HTTPException(502, "Video provider returned an invalid task")
    if isinstance(payload.get("status"), str):
        payload["status"] = payload["status"].strip().lower()
    upstream_id = payload.get("id")
    if not isinstance(upstream_id, str) or not upstream_id.strip():
        raise HTTPException(502, "Video provider returned no task ID; do not automatically create another task")
    return payload


def _public_task(
    payload: dict, job: dict, cost: float | None = None, *,
    currency: str = "USD", native_cost: float | None = None, estimated: bool = False,
) -> dict:
    result = dict(payload)
    # Ссылки провайдера открываются только его ключом; клиент качает через content_url.
    result.pop("unsigned_urls", None)
    usage = payload.get("usage")
    usage = dict(usage) if isinstance(usage, dict) else {}
    provider_billing = result.get("billing")
    if currency != "USD" and (not isinstance(provider_billing, dict) or provider_billing.get("currency") == currency):
        result.pop("billing", None)
    if (
        isinstance(provider_billing, dict)
        and provider_billing.get("currency") == currency
        and provider_billing.get("status") not in (None, "settled")
    ):
        result["billing"] = {key: provider_billing[key] for key in (
            "currency", "status", "net_amount", "reserved_amount",
        ) if key in provider_billing}
    elif currency != "USD" and native_cost is not None:
        result["billing"] = {"currency": currency, "net_amount": native_cost, "status": "settled"}
    usage["cost"] = cost
    if estimated:
        usage["is_estimated"] = True
    result["usage"] = usage
    result.update(
        id=job["id"], model=job["gateway_model"],
        polling_url=f"/v1/videos/{job['id']}",
        content_url=f"/v1/videos/{job['id']}/content",
    )
    return result


def _track_job(request: Request, payload: dict, job: dict) -> None:
    """Keep an unfinished task on the live requests page between client polls."""
    registry = get_active_requests_registry(request.app)
    record_id = f"video:{job['id']}"
    if payload.get("status") in TERMINAL_TASK_STATUSES:
        registry.finish(record_id)
        return
    registry.track_job(
        record_id,
        started_at=datetime.fromisoformat(job["created_at"]),
        api_key_id=getattr(request.state, "api_key_id", None),
        gateway_model=job["gateway_model"],
        operation=OPERATION,
        provider=job["route"]["provider"],
        model=job["route"]["model"],
        x_title=extract_request_x_title(request),
    )


async def _record_status(request: Request, payload: dict, job: dict) -> None:
    """Keep the provider's latest task state for the admin jobs page."""
    observed = observe_job_status(
        payload, success=SUCCESS_TASK_STATUSES, failure=TERMINAL_TASK_STATUSES - SUCCESS_TASK_STATUSES,
    )
    if observed is not None:
        await _store(request).record_status(job["id"], *observed)


async def _load_job(request: Request, job_id: str) -> dict:
    job = await _store(request).get(job_id, _owner(request))
    if job is None:
        raise HTTPException(404, "Video task not found")
    enforce_virtual_key_access(request, job["gateway_model"])
    return job


async def _account_task(request: Request, owner, payload: dict, job: dict, status_code: int = 200):
    route = job["route"]
    provider = route["provider"]
    registry = owner.cost_rate_registry
    exchange = get_provider_cost_currency(registry, provider)
    currency = exchange.currency if exchange else "USD"
    if payload.get("status") != "completed":
        await release_operation(owner)
        return JSONResponse(_public_task(payload, job, currency=currency), status_code=status_code)
    billing_info = payload.get("billing")
    billed_currency = billing_info.get("currency") if isinstance(billing_info, dict) else None
    if billed_currency and billed_currency != currency:
        logger.warning(
            "Video provider %s billed task %s in %s, but its usage_cost_currency is %s; cost is not recorded",
            provider, job["id"], billed_currency, currency,
        )
        await release_operation(owner)
        return JSONResponse(_public_task(payload, job, currency=currency), status_code=status_code)
    try:
        amount, estimated = video_cost_details(payload, currency=currency)
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(502, "Video provider returned an invalid cost") from exc
    billing = job["billing_payload"]
    cost_usd = None
    if amount is not None:
        cost_usd, native_costs = resolve_provider_usage_cost(amount, provider, registry)
        if billing is None:
            billing = await _store(request).freeze_billing(
                job["id"], {"usage": {"cost": cost_usd, "is_estimated": estimated},
                            **({"native_costs": native_costs} if native_costs else {})},
            )
    if exchange is not None and billing is not None and "native_costs" not in billing:
        # A legacy task may already have a USD charge with this event ID.
        await release_operation(owner)
        return JSONResponse(
            _public_task(payload, job, cost_usd, currency=currency, native_cost=amount), status_code=status_code,
        )
    if billing is None:
        # Missing settlement is unknown, not a free or flat-priced generation.
        await release_operation(owner)
        return JSONResponse(_public_task(payload, job, currency=currency), status_code=status_code)
    created_at = datetime.fromisoformat(job["created_at"])
    observation = parse_upstream_operation_observation(
        billing, policy=owner.context.policy, gateway_model=job["gateway_model"],
        provider=None, model=None, cost_rate_registry=owner.cost_rate_registry,
        operation_cost_calculator_registry=owner.operation_cost_calculator_registry,
        occurred_at=created_at,
        # Generation time as the gateway saw it: from task creation to this completed poll.
        duration_ms=max(0, int((datetime.now(UTC) - created_at).total_seconds() * 1000)),
    )
    native_costs = tuple(billing.get("native_costs", ()))
    if native_costs:
        observation = replace(observation, usage=replace(observation.usage, native_costs=native_costs))
        currency = observation.usage.native_costs[0][0]
    else:
        amount = None
    return await finalize_buffered_operation(
        owner, JSONResponse(
            _public_task(
                payload, job, observation.usage.cost, currency=currency, native_cost=amount,
                estimated=observation.usage.is_estimated,
            ),
            status_code=status_code,
        ), observation,
        provenance=OperationEventProvenance(
            event_id=job["id"], method="POST", route_template="/v1/videos",
            provider=route["provider"], model=route["model"],
        ),
    )


async def _fetch_video_status(request: Request, job: dict, url: str, headers: dict, client) -> dict:
    try:
        upstream = await client.get(f"{url}/{quote(job['upstream_id'], safe='')}", headers=headers)
    except httpx.RequestError as exc:
        raise HTTPException(502, "Video provider status request failed") from exc
    if upstream.is_error:
        raise HTTPException(upstream.status_code, "Video provider status request failed")
    payload = _task_payload(upstream)
    if payload["id"] != job["upstream_id"]:
        raise HTTPException(502, "Video provider returned a different task ID")
    _track_job(request, payload, job)
    await _record_status(request, payload, job)
    return payload


async def _with_accounting(request: Request, operation):
    owner = None
    try:
        owner = take_operation_terminal_owner(request)
        return await operation(owner)
    except AccountingError as exc:
        if owner is not None:
            await release_operation_if_open(owner, primary_error=exc)
        return accounting_error_response(request, exc, use=AccountingHttpUse.ADMISSION)
    except BaseException as exc:
        if owner is not None:
            await release_operation_if_open(owner, primary_error=exc)
        raise


@router.post("/videos")
async def create_video(body: VideoRequest, request: Request):
    async def operation(owner):
        enforce_virtual_key_access(request, body.model)
        store = _store(request)
        snapshot = cast(RuntimeSnapshot, request.state.runtime_snapshot)
        routes = snapshot.operation_dispatcher.lookup_routes(SECTION, body.model)
        if not routes:
            raise HTTPException(404, f"No video route configured for model '{body.model}'")
        for index, route in enumerate(routes):
            payload = build_video_payload(body, route.model, route.request_format)
            url, headers, client = await _connection(request, route, body.model)
            if route.request_format == "bettertoken_videos":
                headers["Idempotency-Key"] = request.headers.get("Idempotency-Key") or str(uuid4())
            started_at = time.perf_counter()
            try:
                upstream = await client.post(url, headers=headers, json=payload)
            except httpx.RequestError as exc:
                record_operation_route_attempt(
                    request, operation=OPERATION, gateway_model=body.model, provider=route.provider,
                    model=route.model, success=False, error=exc, started_at=started_at,
                )
                raise HTTPException(502, "Video task acceptance is unknown; no fallback was attempted") from exc
            if upstream.is_error:
                try:
                    error_payload = upstream.json()
                except ValueError:
                    error_payload = None
                provider_error = error_payload.get("error", error_payload) if isinstance(error_payload, dict) else None
                diagnostic = f"HTTP {upstream.status_code}"
                if isinstance(provider_error, dict):
                    code = provider_error.get("code")
                    message = provider_error.get("message")
                    if isinstance(code, (str, int)):
                        diagnostic += f"; code={str(code)[:100]}"
                else:
                    message = provider_error if isinstance(provider_error, str) else upstream.text
                if isinstance(message, str) and message.strip():
                    diagnostic += f"; message={message.strip()}"
                error = HTTPException(upstream.status_code, "Video provider could not create the task")
                error.diagnostic_detail = diagnostic[:500]
                record_operation_route_attempt(
                    request, operation=OPERATION, gateway_model=body.model, provider=route.provider,
                    model=route.model, success=False, error=error, started_at=started_at,
                )
                has_task = isinstance(error_payload, dict) and bool(error_payload.get("id"))
                if upstream.status_code in CREATE_REFUSAL_STATUSES and not has_task and index + 1 < len(routes):
                    logger.warning("Video creation refused by %s (%s); trying next provider", route.provider, upstream.status_code)
                    continue
                raise error
            payload = _task_payload(upstream)
            # Capture the exact endpoint, but resolve credentials from the current provider config.
            stored_route = {
                "provider": route.provider, "model": route.model, "target_path": url,
                "request_format": route.request_format,
                "custom_headers": route.custom_headers,
            }
            request_id = request.headers.get("Idempotency-Key", "")
            job = await store.create(
                _owner(request), body.model, stored_route, payload["id"],
                request_id=request_id if request_id.startswith("request_") else None,
            )
            record_operation_route_attempt(
                request, operation=OPERATION, gateway_model=body.model, provider=route.provider,
                model=route.model, success=True, started_at=started_at,
            )
            _track_job(request, payload, job)
            await _record_status(request, payload, job)
            return await _account_task(request, owner, payload, job, upstream.status_code)
        raise HTTPException(502, "All video providers refused task creation")

    return await _with_accounting(request, operation)


@router.get("/videos/{job_id}")
async def get_video(job_id: str, request: Request):
    async def operation(owner):
        job = await _load_job(request, job_id)
        route = OperationRoute(**job["route"])
        url, headers, client = await _connection(request, route, job["gateway_model"])
        payload = await _fetch_video_status(request, job, url, headers, client)
        return await _account_task(request, owner, payload, job)

    return await _with_accounting(request, operation)


@router.get("/videos/{job_id}/content")
async def get_video_content(job_id: str, request: Request):
    async def account(owner):
        job = await _load_job(request, job_id)
        route = OperationRoute(**job["route"])
        url, headers, client = await _connection(request, route, job["gateway_model"])
        if job["billing_payload"] is None:
            payload = await _fetch_video_status(request, job, url, headers, client)
            if payload.get("status") != "completed":
                await release_operation(owner)
                raise HTTPException(409, "Video task is not completed")
        else:
            payload = {"id": job["upstream_id"], "status": "completed"}
        await _account_task(request, owner, payload, job)
        return job, route, url, headers, client

    result = await _with_accounting(request, account)
    if not isinstance(result, tuple):
        return result
    job, route, url, headers, client = result
    if "range" in request.headers:
        headers["Range"] = request.headers["range"]
    target = f"{url}/{quote(job['upstream_id'], safe='')}/content"
    try:
        upstream = await client.send(client.build_request("GET", target, headers=headers), stream=True)
    except httpx.RequestError as exc:
        raise HTTPException(502, "Video download failed") from exc
    if upstream.is_error or upstream.is_redirect:
        await upstream.aclose()
        raise HTTPException(upstream.status_code if upstream.is_error else 502, "Video download failed")

    async def content():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()

    response_headers = {
        key: upstream.headers[key]
        for key in ("content-type", "content-disposition", "content-range", "accept-ranges")
        if key in upstream.headers
    }
    snapshot = cast(RuntimeSnapshot, request.state.runtime_snapshot)
    if get_provider_cost_currency(snapshot.cost_rate_registry, route.provider) is None:
        response_headers["x-cost-usd"] = "0"
    return StreamingResponse(
        content(), status_code=upstream.status_code, headers=response_headers,
        background=BackgroundTask(upstream.aclose),
    )
