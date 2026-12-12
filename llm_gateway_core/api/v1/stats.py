import asyncio
import logging
import httpx
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, UTC
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, Request, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from llm_gateway_core.config.loader import (
    ANTHROPIC_API_VERSION,
    resolve_provider_api_key_value,
    resolve_provider_config_auth_headers,
    resolve_provider_config_api_keys,
)
from llm_gateway_core.config.paths import STATIC_DIR
from llm_gateway_core.db.api_keys_db import ApiKeyRecord
from llm_gateway_core.db.tokens_usage_db import (
    _normalize_since_timestamp,
    validate_usage_records_pagination,
)
from llm_gateway_core.db.fallback_events_db import validate_fallback_records_pagination
from llm_gateway_core.db.rejections_db import VALID_CATEGORIES
from llm_gateway_core.middleware.auth import ROLE_MASTER, ROLE_USER
from llm_gateway_core.services.opencode_zen import (
    OPENCODE_ZEN_PROVIDER,
    relay_opencode_zen_chat,
    upstream_http_status,
)
from llm_gateway_core.services.upstream_routing_state import fingerprint_api_key
from llm_gateway_core.utils.api_keys import split_api_keys
from llm_gateway_core.utils.html_cache import get_template
from llm_gateway_core.utils.ttl_cache import AsyncTtlCache

if TYPE_CHECKING:
    from llm_gateway_core.config.loader import ConfigLoader
    from llm_gateway_core.services.runtime_config import AppServices, RuntimeSnapshot

stats_router = APIRouter()

HTML_DIR = STATIC_DIR

# Dashboards poll these endpoints every few seconds from every open tab; a
# short-lived cache keeps SQLite from re-aggregating the whole table for
# each tab. 30s is well below the granularity of the smallest period bucket
# ('hour' updates per minute in the UI), so user-perceived freshness is
# unaffected.
USAGE_STATS_CACHE_TTL_SECONDS = 30.0
ANALYTICS_DASHBOARD_CACHE_TTL_SECONDS = 15.0
UPSTREAM_HEALTH_PROBE_CONCURRENCY = 8
_usage_stats_cache = AsyncTtlCache(USAGE_STATS_CACHE_TTL_SECONDS)
_fallback_stats_cache = AsyncTtlCache(USAGE_STATS_CACHE_TTL_SECONDS)
_upstream_stats_cache = AsyncTtlCache(USAGE_STATS_CACHE_TTL_SECONDS)
_analytics_dashboard_cache = AsyncTtlCache(
    ANALYTICS_DASHBOARD_CACHE_TTL_SECONDS,
    max_entries=128,
)

ANALYTICS_RANGES = {
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "14d": timedelta(days=14),
    "30d": timedelta(days=30),
    "90d": timedelta(days=90),
    "180d": timedelta(days=180),
    "365d": timedelta(days=365),
    "12m": timedelta(days=365),
}
ANALYTICS_BUCKETS = {"hour", "day", "week", "month"}


def _capture_app_services(request: Request) -> "AppServices":
    return cast("AppServices", request.app.state.services)


def _capture_runtime_snapshot(request: Request) -> "RuntimeSnapshot":
    return cast("RuntimeSnapshot", request.state.runtime_snapshot)


def _effective_api_key_filter(request: Request) -> int | None:
    """Return the ``api_key_id`` filter to apply for the current caller.

    Master callers always see the full usage set. Virtual-key callers are
    always scoped to their own ``api_key_id`` so they can only inspect their
    own statistics.
    """
    role = getattr(request.state, "api_key_role", None)
    if role == ROLE_USER:
        api_key_id = getattr(request.state, "api_key_id", None)
        if api_key_id is None:
            raise HTTPException(status_code=401, detail="Virtual key session is missing api_key_id.")
        return api_key_id
    if role != ROLE_MASTER:
        raise HTTPException(status_code=401, detail="Authenticated API key role is not recognized.")
    return None


def _resolve_usage_records_api_key_filter(
    request: Request,
    requested_api_key_id: int | None,
) -> int | None:
    """Resolve ``api_key_id`` scope for ``/api/usage-records``.

    Virtual-key callers are ALWAYS locked to their own ``api_key_id`` regardless
    of query parameters. Master callers may optionally filter by a positive
    ``api_key_id``.
    """
    role = getattr(request.state, "api_key_role", None)
    if role == ROLE_USER:
        api_key_id = getattr(request.state, "api_key_id", None)
        if api_key_id is None:
            raise HTTPException(status_code=401, detail="Virtual key session is missing api_key_id.")
        return api_key_id
    if role != ROLE_MASTER:
        raise HTTPException(status_code=401, detail="Authenticated API key role is not recognized.")
    if requested_api_key_id is not None and requested_api_key_id > 0:
        return requested_api_key_id
    return None


def _is_master_caller(request: Request) -> bool:
    return getattr(request.state, "api_key_role", None) == ROLE_MASTER


def _optional_query_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _parse_bool_query(value: str | None) -> bool | None:
    cleaned = _optional_query_value(value)
    if cleaned is None:
        return None
    normalized = cleaned.lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise HTTPException(status_code=400, detail="estimated must be true or false.")


def _resolve_analytics_window(range_name: str, bucket: str | None) -> tuple[datetime, datetime, str]:
    if range_name not in ANALYTICS_RANGES:
        raise HTTPException(
            status_code=400,
            detail="range must be one of: " + ", ".join(ANALYTICS_RANGES),
        )
    resolved_bucket = bucket or ("hour" if range_name == "24h" else "month" if range_name == "12m" else "day")
    if resolved_bucket not in ANALYTICS_BUCKETS:
        raise HTTPException(
            status_code=400,
            detail="bucket must be one of: " + ", ".join(sorted(ANALYTICS_BUCKETS)),
        )
    end_date = datetime.now(UTC)
    return end_date - ANALYTICS_RANGES[range_name], end_date, resolved_bucket


def _resolve_analytics_scope(
    request: Request,
    requested_api_key_id: int | None,
    api_key_scope: str | None,
) -> tuple[str, int | None, bool, str]:
    role = getattr(request.state, "api_key_role", None)
    if role == ROLE_USER:
        api_key_id = getattr(request.state, "api_key_id", None)
        if api_key_id is None:
            raise HTTPException(status_code=401, detail="Virtual key session is missing api_key_id.")
        return role, api_key_id, False, "own"

    if role != ROLE_MASTER:
        raise HTTPException(status_code=401, detail="Authenticated API key role is not recognized.")

    scope = _optional_query_value(api_key_scope) or "all"
    if scope not in {"all", "unattributed"}:
        raise HTTPException(status_code=400, detail="api_key_scope must be 'all' or 'unattributed'.")
    if scope == "unattributed":
        return role, None, True, "unattributed"
    return role, None, False, "all"


def _serialize_api_key_option(record: ApiKeyRecord) -> dict:
    return {
        "id": record.id,
        "name": record.name,
        "disabled": record.disabled,
        "budget_usd": record.budget_usd,
        "spent_usd": record.spent_usd,
        "budget_period": record.budget_period,
        "last_used_at": record.last_used_at,
    }


def _attach_api_key_names(rows: list[dict], key_names: dict[int, str]) -> list[dict]:
    enriched = []
    for row in rows:
        item = dict(row)
        label = str(item.get("label") or "")
        if label == "unattributed":
            item["api_key_id"] = None
            item["api_key_name"] = "Unattributed"
        else:
            try:
                key_id = int(label)
            except ValueError:
                item["api_key_id"] = None
                item["api_key_name"] = label or "Unknown"
            else:
                item["api_key_id"] = key_id
                item["api_key_name"] = key_names.get(key_id, f"Virtual key #{key_id}")
        enriched.append(item)
    return enriched


def _empty_rejection_dashboard() -> dict:
    return {
        "summary": {"rejections": 0},
        "series": [],
        "categories": [],
        "status_codes": [],
        "recent": [],
    }


def _merge_fallback_outcomes(rows: list[dict], outcomes: list[dict]) -> list[dict]:
    """Attach fallback attempt/error stats to usage breakdown rows by label."""
    by_label = {str(item.get("label")): item for item in outcomes}
    merged = []
    for row in rows:
        item = dict(row)
        outcome = by_label.get(str(item.get("label")))
        item["fallback_attempts"] = int(outcome["attempts"]) if outcome else 0
        item["fallback_errors"] = int(outcome["errors"]) if outcome else 0
        item["fallback_success_rate"] = outcome["success_rate"] if outcome else None
        merged.append(item)
    return merged


def _filter_complete_usage_rows(rows: list[dict]) -> list[dict]:
    return [
        row for row in rows
        if row.get("gateway_model") is not None
        and row.get("provider") is not None
        and row.get("model") is not None
    ]


def _mark_completed_usage_rows(rows: list[dict]) -> list[dict]:
    completed_rows = []
    for row in rows:
        completed_row = dict(row)
        completed_row["status"] = "completed"
        completed_rows.append(completed_row)
    return completed_rows


@stats_router.get("/ui/usage-stats", response_class=HTMLResponse, tags=["Usage Stats UI"])
async def get_usage_stats_page(request: Request):
    """Serves the HTML page for the token usage statistics viewer."""
    stats_html_path = HTML_DIR / "usage-stats.html"
    if not stats_html_path.exists():
        logging.error(f"Usage stats HTML file not found at {stats_html_path}")
        raise HTTPException(status_code=404, detail="Usage statistics page not found.")
    try:
        return HTMLResponse(content=await get_template(stats_html_path))
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error reading usage stats HTML file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not load usage statistics page.") from e


@stats_router.get("/ui/overview", response_class=HTMLResponse, tags=["Usage Stats UI"])
async def get_overview_page(request: Request):
    """Serves the HTML page for the gateway overview / landing dashboard."""
    overview_html_path = HTML_DIR / "overview.html"
    if not overview_html_path.exists():
        logging.error(f"Overview HTML file not found at {overview_html_path}")
        raise HTTPException(status_code=404, detail="Overview page not found.")
    try:
        return HTMLResponse(content=await get_template(overview_html_path))
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error reading overview HTML file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not load overview page.") from e


@stats_router.get("/ui/live", response_class=HTMLResponse, tags=["Usage Stats UI"])
async def get_live_page(request: Request):
    """Serves the HTML page for the live server load report."""
    live_html_path = HTML_DIR / "live.html"
    if not live_html_path.exists():
        logging.error(f"Live HTML file not found at {live_html_path}")
        raise HTTPException(status_code=404, detail="Live page not found.")
    try:
        return HTMLResponse(content=await get_template(live_html_path))
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error reading live HTML file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not load live page.") from e


@stats_router.get("/ui/failures", response_class=HTMLResponse, tags=["Usage Stats UI"])
async def get_failures_page(request: Request):
    """Serves the HTML page for the model failures report."""
    failures_html_path = HTML_DIR / "failures.html"
    if not failures_html_path.exists():
        logging.error(f"Failures HTML file not found at {failures_html_path}")
        raise HTTPException(status_code=404, detail="Failures page not found.")
    try:
        return HTMLResponse(content=await get_template(failures_html_path))
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error reading failures HTML file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not load failures page.") from e


@stats_router.get("/ui/activity", response_class=HTMLResponse, tags=["Usage Stats UI"])
async def get_activity_page(request: Request):
    """Serves the HTML page for the unified request activity journal."""
    activity_html_path = HTML_DIR / "activity.html"
    if not activity_html_path.exists():
        logging.error(f"Activity HTML file not found at {activity_html_path}")
        raise HTTPException(status_code=404, detail="Activity page not found.")
    try:
        return HTMLResponse(content=await get_template(activity_html_path))
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error reading activity HTML file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not load activity page.") from e


@stats_router.get("/api/usage-stats/dashboard", response_class=JSONResponse, tags=["Usage Stats API"])
async def get_usage_stats_dashboard(
    request: Request,
    range_name: str = Query("30d", alias="range"),
    bucket: str | None = None,
    api_key_id: int | None = None,
    api_key_scope: str | None = None,
    operation: str | None = None,
    gateway_model: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    x_title: str | None = None,
):
    return await get_analytics_dashboard(
        request,
        range_name=range_name,
        bucket=bucket,
        api_key_id=api_key_id,
        api_key_scope=api_key_scope,
        operation=operation,
        gateway_model=gateway_model,
        provider=provider,
        model=model,
        x_title=x_title,
    )


@stats_router.get("/api/usage-stats/{period}", response_class=JSONResponse, tags=["Usage Stats API"])
async def get_aggregated_stats(request: Request, period: str, api_key_id: int | None = None):
    """
    Fetches aggregated token usage statistics by the specified period and model.
    """
    tokens_usage_db = _capture_app_services(request).tokens_usage_db

    try:
        # Validate period input
        if period not in ['hour', 'day', 'week', 'month']:
            raise HTTPException(status_code=400, detail="Invalid period. Must be 'hour', 'day', 'week', or 'month'.")

        api_key_id_filter = _effective_api_key_filter(request)

        async def _fetch():
            end_date = datetime.now(UTC)
            start_date = None
            if period == 'hour':
                start_date = end_date - timedelta(hours=24)
            elif period == 'day':
                start_date = end_date - timedelta(weeks=2)
            elif period == 'week':
                start_date = end_date - timedelta(weeks=15)
            elif period == 'month':
                start_date = end_date - timedelta(days=365) # Approximately 12 months

            rows = await tokens_usage_db.get_aggregated_usage(
                period,
                start_date=start_date,
                end_date=end_date,
                api_key_id=api_key_id_filter,
            )
            return _filter_complete_usage_rows(rows)

        cache_key = (period, api_key_id_filter)
        aggregated_data = await _usage_stats_cache.get_or_compute(cache_key, _fetch)
        return JSONResponse(content=aggregated_data)
    except HTTPException as he:
        raise he
    except Exception as e:
        logging.error(f"Error fetching aggregated usage statistics for period '{period}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not retrieve usage statistics.") from e

@stats_router.get("/api/usage-records", response_class=JSONResponse, tags=["Usage Stats API"])
async def get_usage_records(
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
    """
    Fetches the latest token usage records with pagination and optional server-side filters.
    """
    services = _capture_app_services(request)
    tokens_usage_db = services.tokens_usage_db
    active_requests_registry = services.active_requests_registry

    try:
        limit, offset = validate_usage_records_pagination(limit, offset)
        api_key_id_filter = _resolve_usage_records_api_key_filter(request, api_key_id)
        provider_filter = _optional_query_value(provider)
        model_filter = _optional_query_value(model)
        operation_filter = _optional_query_value(operation)
        request_id_filter = _optional_query_value(request_id)
        since_filter = _normalize_since_timestamp(_optional_query_value(since))

        filter_kwargs = {
            "api_key_id": api_key_id_filter,
            "provider": provider_filter,
            "model": model_filter,
            "operation": operation_filter,
            "request_id": request_id_filter,
            "since": since_filter,
        }

        active_records = active_requests_registry.list_records(**filter_kwargs)
        active_count = len(active_records)
        active_page_records = active_records[offset:offset + limit] if limit else []
        completed_limit = max(0, limit - len(active_page_records))
        completed_offset = max(0, offset - active_count) if offset >= active_count else 0

        async def _fetch_completed_records():
            if completed_limit == 0:
                return []
            return await tokens_usage_db.get_latest_usage_records(
                limit=completed_limit,
                offset=completed_offset,
                **filter_kwargs,
            )

        completed_records, completed_total_records, totals = await asyncio.gather(
            _fetch_completed_records(),
            tokens_usage_db.get_total_records_count(**filter_kwargs),
            tokens_usage_db.get_usage_records_totals(**filter_kwargs),
        )
        records = active_page_records + _mark_completed_usage_rows(completed_records)
        if not _is_master_caller(request):
            # IP клиента видит только master; user-agent и остальное - свои же запросы.
            for record in records:
                record.pop("client_ip", None)
        return JSONResponse(
            content={
                "records": records,
                "total_records": active_count + completed_total_records,
                "totals": totals,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException as he:
        raise he
    except Exception as e:
        logging.error(f"Error fetching usage records: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not retrieve usage records.") from e


@stats_router.get("/api/analytics-dashboard", response_class=JSONResponse, tags=["Analytics Dashboard API"])
async def get_analytics_dashboard(
    request: Request,
    range_name: str = Query("30d", alias="range"),
    bucket: str | None = None,
    api_key_id: int | None = None,
    api_key_scope: str | None = None,
    operation: str | None = None,
    gateway_model: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    upstream_key_fingerprint: str | None = None,
    usage_source: str | None = None,
    x_title: str | None = None,
    estimated: str | None = None,
    cost_source: str | None = None,
    rejection_category: str | None = None,
    rejection_status_code: int | None = None,
    compare: str | None = None,
):
    """Return a full scoped analytics payload for the usage statistics UI."""
    services = _capture_app_services(request)
    tokens_usage_db = services.tokens_usage_db
    fallback_events_db = services.fallback_events_db
    rejections_db = services.rejections_db
    api_keys_db = services.api_keys_db
    active_requests_registry = services.active_requests_registry

    start_date, end_date, resolved_bucket = _resolve_analytics_window(range_name, bucket)
    role, api_key_id_filter, api_key_unattributed, scope_name = _resolve_analytics_scope(
        request,
        api_key_id,
        api_key_scope,
    )
    is_master = role == ROLE_MASTER
    operation_filter = _optional_query_value(operation)
    gateway_model_filter = _optional_query_value(gateway_model)
    provider_filter = _optional_query_value(provider)
    model_filter = _optional_query_value(model)
    usage_source_filter = _optional_query_value(usage_source)
    x_title_filter = _optional_query_value(x_title)
    if upstream_key_fingerprint and not is_master:
        raise HTTPException(status_code=403, detail="upstream_key_fingerprint filter is available only to the master API key.")
    upstream_key_filter = _optional_query_value(upstream_key_fingerprint) if is_master else None
    estimated_filter = _parse_bool_query(estimated)
    cost_source_filter = _optional_query_value(cost_source)
    if cost_source_filter not in (None, "upstream", "token_registry", "other", "mixed", "unknown"):
        raise HTTPException(status_code=400, detail="Invalid cost_source.")
    rejection_category_filter = _optional_query_value(rejection_category)
    if rejection_category_filter is not None and rejection_category_filter not in VALID_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail="rejection_category must be one of: " + ", ".join(sorted(VALID_CATEGORIES)),
        )
    if rejection_status_code is not None and rejection_status_code <= 0:
        raise HTTPException(status_code=400, detail="rejection_status_code must be a positive integer.")
    compare_filter = _optional_query_value(compare)
    if compare_filter is not None and compare_filter != "previous":
        raise HTTPException(status_code=400, detail="compare must be 'previous'.")

    cache_key = (
        role,
        api_key_id_filter,
        api_key_unattributed,
        scope_name,
        range_name,
        resolved_bucket,
        operation_filter,
        gateway_model_filter,
        provider_filter,
        model_filter,
        upstream_key_filter,
        usage_source_filter,
        x_title_filter,
        estimated_filter,
        cost_source_filter,
        rejection_category_filter,
        rejection_status_code,
        compare_filter,
    )

    async def _compute_dashboard() -> dict[str, Any]:
        warnings: list[str] = []
        routing_filters_active = any(
            [
                operation_filter,
                gateway_model_filter,
                provider_filter,
                model_filter,
                upstream_key_filter,
                usage_source_filter,
                x_title_filter,
                estimated_filter is not None,
                cost_source_filter is not None,
            ]
        )
        include_rejections = not routing_filters_active
        if routing_filters_active:
            warnings.append(
                "Rejection analytics are hidden while usage routing filters are active because rejection events are not stored with those fields."
            )

        if is_master:
            api_key_records = await asyncio.to_thread(api_keys_db.list_all)
        else:
            own_record = await asyncio.to_thread(api_keys_db.get_by_id, api_key_id_filter)
            api_key_records = [own_record] if own_record is not None else []
        key_names = {record.id: record.name for record in api_key_records}

        usage_task = tokens_usage_db.get_dashboard_usage(
            resolved_bucket,
            start_date,
            end_date,
            api_key_id=api_key_id_filter,
            api_key_unattributed=api_key_unattributed,
            operation=operation_filter,
            gateway_model=gateway_model_filter,
            provider=provider_filter,
            model=model_filter,
            upstream_key_fingerprint=upstream_key_filter,
            usage_source=usage_source_filter,
            x_title=x_title_filter,
            is_estimated=estimated_filter,
            cost_source=cost_source_filter,
            recent_limit=10,
        )
        options_task = tokens_usage_db.get_dashboard_filter_options(
            start_date,
            end_date,
            api_key_id=api_key_id_filter,
            api_key_unattributed=api_key_unattributed,
        )
        fallback_task = fallback_events_db.get_dashboard_fallback(
            resolved_bucket,
            start_date,
            end_date,
            api_key_id=api_key_id_filter,
            api_key_unattributed=api_key_unattributed,
            operation=operation_filter,
            gateway_model=gateway_model_filter,
            provider=provider_filter,
            model=model_filter,
            upstream_key_fingerprint=upstream_key_filter,
        )
        gather_tasks = [usage_task, options_task, fallback_task]
        if include_rejections:
            gather_tasks.append(
                rejections_db.get_dashboard_rejections(
                    resolved_bucket,
                    start_date,
                    end_date,
                    api_key_id=api_key_id_filter,
                    api_key_unattributed=api_key_unattributed,
                    category=rejection_category_filter,
                    status_code=rejection_status_code,
                )
            )
        if is_master:
            gather_tasks.append(tokens_usage_db.get_lifetime_totals())
        if compare_filter:
            # The window of the same length right before the requested one.
            previous_start = start_date - (end_date - start_date)
            usage_filters = {
                "api_key_id": api_key_id_filter,
                "api_key_unattributed": api_key_unattributed,
                "operation": operation_filter,
                "gateway_model": gateway_model_filter,
                "provider": provider_filter,
                "model": model_filter,
                "upstream_key_fingerprint": upstream_key_filter,
            }
            gather_tasks.append(
                tokens_usage_db.get_dashboard_usage_summary(
                    previous_start,
                    start_date,
                    **usage_filters,
                    usage_source=usage_source_filter,
                    x_title=x_title_filter,
                    is_estimated=estimated_filter,
                    cost_source=cost_source_filter,
                )
            )
            gather_tasks.append(
                fallback_events_db.get_dashboard_fallback_summary(
                    previous_start,
                    start_date,
                    **usage_filters,
                    include_requests=is_master,
                )
            )
        results = await asyncio.gather(*gather_tasks)
        usage_data, filter_options, fallback_data = results[:3]
        next_index = 3
        if include_rejections:
            rejection_data = results[next_index]
            next_index += 1
        else:
            rejection_data = _empty_rejection_dashboard()
        lifetime_data = results[next_index] if is_master else None
        previous_payload = None
        if compare_filter:
            previous_summary, previous_fallback = results[-2:]
            previous_totals = {
                "requests": previous_summary.get("requests", 0),
                "total_tokens": previous_summary.get("total_tokens", 0),
                "cost": previous_summary.get("cost", 0.0),
                "cost_saved": previous_summary.get("cost_saved", 0.0),
            }
            if "duration_p95_ms" in previous_summary:
                previous_totals["duration_p95_ms"] = previous_summary.get("duration_p95_ms")
            if "tokens_per_second" in previous_summary:
                previous_totals["tokens_per_second"] = previous_summary.get("tokens_per_second")
            if previous_summary.get("native_costs"):
                previous_totals["native_costs"] = previous_summary["native_costs"]
            previous_payload = {
                "totals": previous_totals,
                "fallback": {"summary": previous_fallback["summary"]},
            }
            if is_master:
                previous_payload["fallback"]["requests"] = previous_fallback["requests"]

        active_records = active_requests_registry.list_records(
            api_key_id=api_key_id_filter if not api_key_unattributed else None
        )
        if api_key_unattributed:
            active_records = [row for row in active_records if row.get("api_key_id") is None]
        if operation_filter:
            active_records = [row for row in active_records if row.get("operation") == operation_filter]
        if gateway_model_filter:
            active_records = [row for row in active_records if row.get("gateway_model") == gateway_model_filter]
        if provider_filter:
            active_records = [row for row in active_records if row.get("provider") == provider_filter]
        if model_filter:
            active_records = [row for row in active_records if row.get("model") == model_filter]
        if upstream_key_filter:
            active_records = [
                row for row in active_records
                if row.get("upstream_key_fingerprint") == upstream_key_filter
            ]
        if usage_source_filter:
            active_records = [row for row in active_records if row.get("usage_source") == usage_source_filter]
        if x_title_filter:
            active_records = [row for row in active_records if row.get("x_title") == x_title_filter]
        if cost_source_filter is not None:
            active_records = []
        if estimated_filter is not None:
            active_records = [
                row for row in active_records
                if bool(row.get("is_estimated")) == estimated_filter
            ]

        usage_summary = usage_data["summary"]
        total_tokens = int(usage_summary.get("total_tokens") or 0)
        total_cost = float(usage_summary.get("cost") or 0.0)
        cost_per_million_tokens = (total_cost / total_tokens * 1_000_000) if total_tokens else 0.0

        breakdowns = dict(usage_data["breakdowns"])
        breakdowns["api_keys"] = _attach_api_key_names(breakdowns.get("api_keys", []), key_names)
        breakdowns["providers"] = _merge_fallback_outcomes(
            breakdowns.get("providers", []), fallback_data.get("providers", [])
        )
        breakdowns["resolved_targets"] = _merge_fallback_outcomes(
            breakdowns.get("resolved_targets", []), fallback_data.get("targets", [])
        )
        if not is_master:
            breakdowns["api_keys"] = []
            breakdowns["upstream_keys"] = []

        if is_master:
            fallback_payload = {
                key: value
                for key, value in fallback_data.items()
                if key not in {"providers", "targets"}
            }
        else:
            fallback_payload = {
                "summary": fallback_data["summary"],
                "series": fallback_data["series"],
                "error_types": [],
                "upstream": [],
            }

        reliability = {
            "fallback": fallback_payload,
            "rejections": rejection_data,
        }

        filter_options["api_keys"] = [_serialize_api_key_option(record) for record in api_key_records] if is_master else []
        if not is_master:
            filter_options["upstream_keys"] = []

        recent_records = active_records[:5] + _mark_completed_usage_rows(usage_data.get("recent_records", []))
        if not is_master:
            recent_records = [
                {key: value for key, value in row.items() if key != "upstream_key_fingerprint"}
                for row in recent_records
            ]

        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "scope": {
                "role": role,
                "api_key_id": api_key_id_filter,
                "api_key_scope": scope_name,
                "can_filter_keys": False,
                "can_filter_upstream_keys": is_master,
            },
            "filters": {
                "range": range_name,
                "bucket": resolved_bucket,
                "api_key_id": None,
                "api_key_scope": scope_name,
                "operation": operation_filter,
                "gateway_model": gateway_model_filter,
                "provider": provider_filter,
                "model": model_filter,
                "upstream_key_fingerprint": upstream_key_filter,
                "usage_source": usage_source_filter,
                "x_title": x_title_filter,
                "estimated": estimated_filter,
                "cost_source": cost_source_filter,
                "rejection_category": rejection_category_filter,
                "rejection_status_code": rejection_status_code,
            },
            "totals": {
                **usage_summary,
                "active_requests": len(active_records),
                "fallback_attempts": fallback_payload["summary"]["attempts"],
                "fallback_errors": fallback_payload["summary"]["errors"],
                "fallback_success_rate": fallback_payload["summary"]["success_rate"],
                "rejections": reliability["rejections"]["summary"]["rejections"],
                "cost_per_million_tokens": cost_per_million_tokens,
            },
            "lifetime": lifetime_data,
            "previous": previous_payload,
            "series": {
                "usage": usage_data["series"],
                "fallback": fallback_payload["series"],
                "rejections": rejection_data["series"],
            },
            "breakdowns": breakdowns,
            "reliability": reliability,
            "recent_records": recent_records,
            "filter_options": filter_options,
            "warnings": warnings,
        }

    payload = await _analytics_dashboard_cache.get_or_compute(cache_key, _compute_dashboard)
    return JSONResponse(content=payload)


def _get_period_start_date(period: str) -> datetime | None:
    """Calculate start_date based on period for consistent use across endpoints."""
    end_date = datetime.now(UTC)
    if period == 'hour':
        return end_date - timedelta(hours=24)
    elif period == 'day':
        return end_date - timedelta(weeks=2)
    elif period == 'week':
        return end_date - timedelta(weeks=15)
    elif period == 'month':
        return end_date - timedelta(days=365)
    return None


def _iter_fallback_targets(fallback_rules: dict):
    for config in fallback_rules.values():
        if not isinstance(config, dict):
            continue
        for rule in config.get("fallback_models") or []:
            if isinstance(rule, dict):
                yield rule
        context_rule = config.get("context_overflow_fallback")
        if isinstance(context_rule, dict):
            yield context_rule


def _build_health_probe_request(
    provider_config,
    model: str,
    api_key: str | None,
    provider_name: str | None = None,
):
    auth_headers = resolve_provider_config_auth_headers(provider_config, api_key)
    if getattr(provider_config, "type", "openai") == "anthropic":
        return (
            f"{provider_config.baseUrl.rstrip('/')}/v1/messages",
            {
                "Content-Type": "application/json",
                "anthropic-version": ANTHROPIC_API_VERSION,
                **auth_headers,
            },
            {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 1,
            },
        )
    headers = {
        "Content-Type": "application/json",
        **auth_headers,
    }
    if provider_name != OPENCODE_ZEN_PROVIDER:
        headers["HTTP-Referer"] = "https://github.com/LKosoj/LLMApiGateway"
        headers["X-Title"] = "LLMGateway Upstream Health"
    return (
        f"{provider_config.baseUrl.rstrip('/')}/chat/completions",
        headers,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 1,
            "temperature": 0,
        },
    )


def _resolve_health_probe_api_keys(provider_config, pool_name: str | None) -> list[str | None]:
    if not pool_name:
        return resolve_provider_config_api_keys(provider_config) or [None]

    pools = getattr(provider_config, "upstream_key_pools", None)
    pool_config = pools.get(pool_name) if isinstance(pools, dict) else None
    if pool_config is None:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid upstream health configuration: upstream_key_pool '{pool_name}' is not configured.",
        )

    api_keys: list[str | None] = []
    for key_spec in pool_config.keys:
        if not getattr(key_spec, "enabled", True):
            continue
        resolved_value = resolve_provider_api_key_value(key_spec.apikey)
        api_keys.extend(split_api_keys(resolved_value))

    if not api_keys:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid upstream health configuration: upstream_key_pool '{pool_name}' has no enabled keys.",
        )
    return api_keys


@dataclass(frozen=True, slots=True)
class _HealthProbeTarget:
    provider: str
    model: str
    upstream_key_fingerprint: str
    url: str
    headers: dict[str, str]
    payload: dict[str, Any]
    http_client: httpx.AsyncClient


def _materialize_health_probe_targets(
    config_loader: "ConfigLoader",
    proxy_http_clients: Mapping[str, httpx.AsyncClient],
    shared_http_client: httpx.AsyncClient,
) -> tuple[_HealthProbeTarget, ...]:
    targets: list[_HealthProbeTarget] = []
    seen_targets: set[tuple[str, str, str]] = set()
    for rule in _iter_fallback_targets(config_loader.fallback_rules):
        provider_name = rule.get("provider")
        provider_model = rule.get("model")
        if not provider_name or not provider_model:
            continue
        provider_config = config_loader.providers_config.get(provider_name)
        if provider_config is None:
            continue
        api_keys = _resolve_health_probe_api_keys(
            provider_config,
            rule.get("upstream_key_pool"),
        )
        effective_client = proxy_http_clients.get(provider_name, shared_http_client)
        for api_key in api_keys:
            key_fingerprint = fingerprint_api_key(api_key)
            target_key = (provider_name, provider_model, key_fingerprint)
            if target_key in seen_targets:
                continue
            seen_targets.add(target_key)
            target_url, headers, payload = _build_health_probe_request(
                provider_config,
                provider_model,
                api_key,
                provider_name,
            )
            targets.append(
                _HealthProbeTarget(
                    provider=provider_name,
                    model=provider_model,
                    upstream_key_fingerprint=key_fingerprint,
                    url=target_url,
                    headers=dict(headers),
                    payload=dict(payload),
                    http_client=effective_client,
                )
            )
    return tuple(targets)


@stats_router.get("/api/fallback-stats/{period}", response_class=JSONResponse, tags=["Fallback Analytics API"])
async def get_fallback_stats(request: Request, period: str):
    """
    Fetches aggregated fallback failure statistics by the specified period.
    Only includes failed attempts (not successes).
    """
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Fallback analytics are available only to the master API key.")

    fallback_events_db = _capture_app_services(request).fallback_events_db

    try:
        if period not in ['hour', 'day', 'week', 'month']:
            raise HTTPException(status_code=400, detail="Invalid period. Must be 'hour', 'day', 'week', or 'month'.")

        async def _fetch():
            start_date = _get_period_start_date(period)
            end_date = datetime.now(UTC)
            return await fallback_events_db.get_aggregated_stats(
                period,
                start_date=start_date,
                end_date=end_date,
            )

        aggregated_data = await _fallback_stats_cache.get_or_compute(period, _fetch)
        return JSONResponse(content=aggregated_data)
    except HTTPException as he:
        raise he
    except Exception as e:
        logging.error(f"Error fetching fallback stats for period '{period}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not retrieve fallback statistics.") from e


@stats_router.get("/api/fallback-records", response_class=JSONResponse, tags=["Fallback Analytics API"])
async def get_fallback_records(
    request: Request,
    limit: int = 25,
    offset: int = 0,
    model: str | None = None,
    provider: str | None = None,
):
    """
    Fetches fallback chain records with pagination and optional model/provider filtering.
    Only includes requests where 2+ attempts were made (i.e., fallbacks occurred).
    """
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Fallback analytics are available only to the master API key.")

    fallback_events_db = _capture_app_services(request).fallback_events_db

    try:
        limit, offset = validate_fallback_records_pagination(limit, offset)
        filter_kwargs: dict[str, str] = {}
        model_filter = _optional_query_value(model)
        provider_filter = _optional_query_value(provider)
        if model_filter is not None:
            filter_kwargs["model"] = model_filter
        if provider_filter is not None:
            filter_kwargs["provider"] = provider_filter
        records, total_records = await fallback_events_db.get_fallback_records(
            limit=limit,
            offset=offset,
            **filter_kwargs,
        )
        return JSONResponse(
            content={
                "records": records,
                "total_records": total_records,
                "total": total_records,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException as he:
        raise he
    except Exception as e:
        logging.error(f"Error fetching fallback records: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not retrieve fallback records.") from e


@stats_router.get("/api/upstream-status", response_class=JSONResponse, tags=["Upstream Analytics API"])
async def get_upstream_status(request: Request):
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Upstream status is available only to the master API key.")
    upstream_state = _capture_app_services(request).upstream_routing_state
    providers_config = _capture_runtime_snapshot(request).config_loader.providers_config or {}
    rows = upstream_state.get_status_rows()
    for row in rows:
        # Breaker state outlives a removed ``circuit_breaker`` block; report it
        # only while the block is configured, as the topology does.
        if getattr(providers_config.get(row.get("provider")), "circuit_breaker", None) is None:
            row.update(circuit_state=None, circuit_open_remaining_seconds=0.0, circuit_recent_failures=0)
    return JSONResponse(content={"rows": rows})


class UpstreamPauseTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provider: str = Field(min_length=1)
    upstream_key_fingerprint: str = Field(min_length=1)
    model: str | None = Field(default=None, min_length=1)


class UpstreamHealthRunFilter(BaseModel):
    """Optional narrowing of a health run; omitted fields match every target."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provider: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1)
    upstream_key_fingerprint: str | None = Field(default=None, min_length=1)


class UpstreamPauseRequest(UpstreamPauseTarget):
    duration_seconds: int = Field(strict=True, gt=0)
    reason: str = Field(min_length=1)


def _upstream_pause_targets(config_loader: "ConfigLoader") -> list[dict[str, str]]:
    targets = []
    for provider, config in config_loader.providers_config.items():
        keys = split_api_keys(resolve_provider_api_key_value(config.apikey))
        for pool in config.upstream_key_pools.values():
            for key in pool.keys:
                if key.enabled:
                    keys.extend(split_api_keys(resolve_provider_api_key_value(key.apikey)))
        for fingerprint in dict.fromkeys(fingerprint_api_key(key) for key in (keys or [None])):
            targets.append({"provider": provider, "upstream_key_fingerprint": fingerprint})
    return targets


@stats_router.get("/admin/upstream-pauses", tags=["Upstream Analytics API"])
async def get_upstream_pauses(request: Request):
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Upstream pauses require the master API key.")
    return {
        "targets": _upstream_pause_targets(_capture_runtime_snapshot(request).config_loader),
        "pauses": _capture_app_services(request).upstream_routing_state.get_manual_pauses(),
    }


@stats_router.post("/admin/upstream-pauses", tags=["Upstream Analytics API"])
async def pause_upstream_key(request: Request, body: UpstreamPauseRequest):
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Upstream pauses require the master API key.")
    target = {"provider": body.provider, "upstream_key_fingerprint": body.upstream_key_fingerprint}
    if target not in _upstream_pause_targets(_capture_runtime_snapshot(request).config_loader):
        raise HTTPException(status_code=404, detail="Configured upstream key not found.")
    upstream_state = _capture_app_services(request).upstream_routing_state
    upstream_state.pause_key(
        body.provider, body.upstream_key_fingerprint, model=body.model,
        duration_seconds=body.duration_seconds, reason=body.reason,
    )
    return {"pauses": upstream_state.get_manual_pauses()}


@stats_router.post("/admin/upstream-pauses/resume", tags=["Upstream Analytics API"])
async def resume_upstream_key(request: Request, body: UpstreamPauseTarget):
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Upstream pauses require the master API key.")
    upstream_state = _capture_app_services(request).upstream_routing_state
    upstream_state.resume_key(body.provider, body.upstream_key_fingerprint, model=body.model)
    return {"pauses": upstream_state.get_manual_pauses()}


async def _probe_opencode_zen_target(target: _HealthProbeTarget, services) -> tuple[str, str | None]:
    zen_request = SimpleNamespace(headers={}, state=SimpleNamespace())
    try:
        response, error = await relay_opencode_zen_chat(
            client=target.http_client,
            target_url=target.url,
            headers=dict(target.headers),
            payload=dict(target.payload),
            request=zen_request,
            is_streaming=False,
            timeout=15.0,
            stream_observation_capacity=services.stream_observation_capacity,
            stream_event_max_bytes=services.stream_event_max_bytes,
        )
    except Exception as exc:
        return "error", exc.__class__.__name__
    if error is None and isinstance(response, dict):
        return "healthy", None
    status = upstream_http_status(error)
    if status in {401, 403}:
        return "invalid", f"HTTP {status}"
    if status is not None:
        return "error", f"HTTP {status}"
    return "error", type(error).__name__ if error is not None else "error"


@stats_router.post("/api/upstream-health/run", response_class=JSONResponse, tags=["Upstream Analytics API"])
async def run_upstream_health_checks(request: Request, body: UpstreamHealthRunFilter | None = None):
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Upstream health checks are available only to the master API key.")

    services = _capture_app_services(request)
    runtime_snapshot = _capture_runtime_snapshot(request)
    upstream_state = services.upstream_routing_state
    targets = _materialize_health_probe_targets(
        runtime_snapshot.config_loader,
        runtime_snapshot.proxy_http_clients,
        services.http_client,
    )
    if body is not None:
        wanted = body.model_dump(exclude_none=True)
        targets = [
            target for target in targets
            if all(getattr(target, field) == value for field, value in wanted.items())
        ]
        if wanted and not targets:
            raise HTTPException(status_code=404, detail="No configured health target matches the filter.")

    semaphore = asyncio.Semaphore(UPSTREAM_HEALTH_PROBE_CONCURRENCY)

    async def _probe_target(target: _HealthProbeTarget) -> dict[str, Any]:
        health_status = "error"
        last_error = None
        async with semaphore:
            if target.provider == OPENCODE_ZEN_PROVIDER:
                health_status, last_error = await _probe_opencode_zen_target(target, services)
            else:
                try:
                    response = await target.http_client.post(
                        target.url,
                        headers=target.headers,
                        json=target.payload,
                        timeout=15.0,
                    )
                    if response.status_code < 400:
                        health_status = "healthy"
                    elif response.status_code in {401, 403}:
                        health_status = "invalid"
                        last_error = f"HTTP {response.status_code}"
                    else:
                        last_error = f"HTTP {response.status_code}"
                except httpx.HTTPError as exc:
                    last_error = exc.__class__.__name__
        upstream_state.mark_health(
            target.provider,
            target.model,
            target.upstream_key_fingerprint,
            health_status,
            last_error,
        )
        return {
            "provider": target.provider,
            "model": target.model,
            "upstream_key_fingerprint": target.upstream_key_fingerprint,
            "health_status": health_status,
            "last_error": last_error,
        }

    checked_rows = list(await asyncio.gather(*(_probe_target(target) for target in targets)))

    return JSONResponse(content={"checked": len(checked_rows), "rows": checked_rows})


@stats_router.get("/api/upstream-stats/{period}", response_class=JSONResponse, tags=["Upstream Analytics API"])
async def get_upstream_stats(request: Request, period: str, api_key_id: int | None = None):
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Upstream analytics are available only to the master API key.")

    fallback_events_db = _capture_app_services(request).fallback_events_db

    try:
        if period not in ['hour', 'day', 'week', 'month']:
            raise HTTPException(status_code=400, detail="Invalid period. Must be 'hour', 'day', 'week', or 'month'.")
        api_key_id_filter = _effective_api_key_filter(request)

        async def _fetch():
            start_date = _get_period_start_date(period)
            end_date = datetime.now(UTC)
            return await fallback_events_db.get_upstream_stats(
                period,
                start_date=start_date,
                end_date=end_date,
                api_key_id=api_key_id_filter,
            )

        cache_key = (period, api_key_id_filter)
        upstream_stats = await _upstream_stats_cache.get_or_compute(cache_key, _fetch)
        return JSONResponse(content=upstream_stats)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error fetching upstream stats for period '{period}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not retrieve upstream statistics.") from e
