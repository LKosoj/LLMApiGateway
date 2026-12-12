"""Попытки запроса: полная цепочка по request_id и неспасённые запросы (все попытки неуспешны)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from ...db.usage_analytics import _normalize_since_timestamp
from .stats import (
    _capture_app_services,
    _effective_api_key_filter,
    _is_master_caller,
    _optional_query_value,
    _resolve_usage_records_api_key_filter,
)

request_trace_router = APIRouter()

# Без явного since смотрим только последнюю неделю: иначе выборка идёт по всему журналу попыток
# (на боевой копии ~1 с на запрос). Старше можно запросить явным since.
DEFAULT_FAILED_WINDOW = timedelta(days=7)


@request_trace_router.get("/api/requests/{request_id}/attempts", response_class=JSONResponse, tags=["Request Trace API"])
async def get_request_attempts(request: Request, request_id: str):
    """Все попытки запроса; user видит только свои и без отпечатка ключа провайдера."""
    api_key_id = _effective_api_key_filter(request)
    is_master = _is_master_caller(request)
    fallback_events_db = _capture_app_services(request).fallback_events_db
    rows = await fallback_events_db.get_request_attempts(request_id, api_key_id=api_key_id)
    if not rows:
        raise HTTPException(status_code=404, detail="Request attempts not found.")
    return JSONResponse(content={
        "request_id": request_id,
        "attempts": [
            {
                "attempt_number": row["attempt_number"],
                "timestamp": row["timestamp"],
                "gateway_model": row["gateway_model"],
                "provider": row["provider"],
                "model": row["model"],
                "success": bool(row["success"]),
                "error_type": row["error_type"],
                "error_message": row["error_message"],
                "duration_ms": row["duration_ms"],
                "cost_usd": row["cost_usd"],
                "operation": row["operation"],
                "upstream_key_fingerprint": row["upstream_key_fingerprint"] if is_master else None,
            }
            for row in rows
        ],
    })


@request_trace_router.get("/api/failed-requests", response_class=JSONResponse, tags=["Request Trace API"])
async def get_failed_requests(
    request: Request,
    limit: int = 25,
    offset: int = 0,
    api_key_id: int | None = None,
    provider: str | None = None,
    model: str | None = None,
    operation: str | None = None,
    request_id: str | None = None,
    since: str | None = None,
):
    """Неспасённые запросы: ни одна попытка не удалась. Одна строка на request_id."""
    api_key_id_filter = _resolve_usage_records_api_key_filter(request, api_key_id)
    is_master = _is_master_caller(request)
    services = _capture_app_services(request)
    fallback_events_db = services.fallback_events_db
    try:
        since_filter = _normalize_since_timestamp(_optional_query_value(since))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if since_filter is None:
        since_filter = (datetime.now(UTC) - DEFAULT_FAILED_WINDOW).isoformat()
    # Выполняющийся запрос ещё может успешно завершиться на следующей попытке.
    active_ids = [
        record["request_id"] for record in services.active_requests_registry.list_records()
    ]
    try:
        rows, total = await fallback_events_db.get_failed_requests(
            limit,
            offset,
            since=since_filter,
            api_key_id=api_key_id_filter,
            operation=_optional_query_value(operation),
            provider=_optional_query_value(provider),
            model=_optional_query_value(model),
            request_id=_optional_query_value(request_id),
            exclude_request_ids=active_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    items = []
    for row in rows:
        item = {
            "request_id": row["request_id"],
            "first_timestamp": row["first_timestamp"],
            "last_timestamp": row["last_timestamp"],
            "gateway_model": row["gateway_model"],
            "operation": row["operation"],
            "attempts": row["attempts"],
            "last_error_type": row["last_error_type"],
            "last_error_message": row["last_error_message"],
            "total_duration_ms": row["total_duration_ms"],
        }
        if is_master:
            item["api_key_id"] = row["api_key_id"]
        items.append(item)
    return JSONResponse(content={"items": items, "total": total, "since": since_filter})
