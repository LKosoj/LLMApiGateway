import json
import logging
import math
from datetime import datetime, UTC

import aiosqlite

from .write_batcher import RUNTIME_PRAGMAS

logger = logging.getLogger(__name__)

MAX_USAGE_RECORDS_LIMIT = 100


def _utc_isoformat(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=UTC)
    else:
        value = value.astimezone(UTC)
    return value.isoformat()


def _normalize_since_timestamp(since: str | None) -> str | None:
    if since is None:
        return None
    if not isinstance(since, str):
        raise ValueError("since must be a valid ISO 8601 datetime string")
    cleaned = since.strip()
    if not cleaned:
        return None
    normalized_input = f"{cleaned[:-1]}+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        dt = datetime.fromisoformat(normalized_input)
    except ValueError as exc:
        raise ValueError("since must be a valid ISO 8601 datetime string") from exc
    return _utc_isoformat(dt)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


_COST_SOURCE_SQL = """COALESCE((
            SELECT CASE
                WHEN tokens_usage.cost_unavailable = 1 THEN 'unknown'
                WHEN o.cost_source = 'component_sum' THEN
                    CASE
                        WHEN (SELECT COUNT(DISTINCT CASE
                            WHEN c.cost_source IN ('upstream', 'token_registry') THEN c.cost_source
                            ELSE 'other' END)
                            FROM accounting_event_components c WHERE c.event_id = o.event_id) > 1 THEN 'mixed'
                        ELSE (SELECT CASE WHEN c.cost_source IN ('upstream', 'token_registry')
                                     THEN c.cost_source ELSE 'other' END
                              FROM accounting_event_components c WHERE c.event_id = o.event_id LIMIT 1)
                    END
                WHEN o.cost_source IN ('upstream', 'token_registry') THEN o.cost_source
                WHEN o.cost_source IN ('operation_configured', 'operation_default') THEN 'other'
                ELSE 'unknown' END
            FROM accounting_outbox o WHERE o.event_id = tokens_usage.accounting_event_id
        ), 'unknown')"""

def _build_usage_records_where(
    *,
    api_key_id: int | None = None,
    provider: str | None = None,
    model: str | None = None,
    operation: str | None = None,
    request_id: str | None = None,
    since: str | None = None,
) -> tuple[str, list]:
    where_parts: list[str] = []
    params: list = []
    if api_key_id is not None:
        where_parts.append("api_key_id = ?")
        params.append(api_key_id)
    provider_clean = provider.strip() if isinstance(provider, str) else ""
    if provider_clean:
        where_parts.append("LOWER(COALESCE(provider, '')) LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(provider_clean.lower())}%")
    model_clean = model.strip() if isinstance(model, str) else ""
    if model_clean:
        pattern = f"%{_escape_like(model_clean.lower())}%"
        where_parts.append(
            "(LOWER(COALESCE(model, '')) LIKE ? ESCAPE '\\'"
            " OR LOWER(COALESCE(gateway_model, '')) LIKE ? ESCAPE '\\')"
        )
        params.extend([pattern, pattern])
    operation_clean = operation.strip() if isinstance(operation, str) else ""
    if operation_clean:
        where_parts.append("LOWER(COALESCE(operation, '')) LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(operation_clean.lower())}%")
    request_id_clean = request_id.strip() if isinstance(request_id, str) else ""
    if request_id_clean:
        where_parts.append("LOWER(COALESCE(request_id, '')) LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(request_id_clean.lower())}%")
    normalized_since = _normalize_since_timestamp(since)
    if normalized_since is not None:
        where_parts.append("timestamp >= ?")
        params.append(normalized_since)
    where_clause = (" WHERE " + " AND ".join(where_parts)) if where_parts else ""
    return where_clause, params


def _period_date_format(period: str) -> str:
    if period == "hour":
        return "%Y-%m-%d %H:00:00"
    if period == "day":
        return "%Y-%m-%d"
    if period == "week":
        return "%Y-W%W"
    if period == "month":
        return "%Y-%m"
    raise ValueError(f"Invalid period: {period}. Must be 'hour', 'day', 'week', or 'month'.")


# Throughput over rows where both completion tokens and a positive duration are
# known; pairing numerator and denominator on the same rows keeps the ratio honest.
_TOKENS_PER_SECOND_SQL = (
    "SUM(CASE WHEN duration_ms > 0 AND completion_tokens IS NOT NULL"
    " THEN completion_tokens ELSE 0 END) * 1000.0"
    " / NULLIF(SUM(CASE WHEN duration_ms > 0 AND completion_tokens IS NOT NULL"
    " THEN duration_ms ELSE 0 END), 0)"
)


def _append_optional_filter(where_parts: list[str], params: list, column: str, value: str | None) -> None:
    if value:
        where_parts.append(f"{column} = ?")
        params.append(value)


def _build_usage_where(
    *,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    api_key_id: int | None = None,
    api_key_unattributed: bool = False,
    operation: str | None = None,
    gateway_model: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    upstream_key_fingerprint: str | None = None,
    usage_source: str | None = None,
    is_estimated: bool | None = None,
    cost_source: str | None = None,
    x_title: str | None = None,
) -> tuple[str, list]:
    where_parts: list[str] = []
    params: list = []
    if start_date:
        where_parts.append("timestamp >= ?")
        params.append(_utc_isoformat(start_date))
    if end_date:
        where_parts.append("timestamp <= ?")
        params.append(_utc_isoformat(end_date))
    if api_key_unattributed:
        where_parts.append("api_key_id IS NULL")
    elif api_key_id is not None:
        where_parts.append("api_key_id = ?")
        params.append(api_key_id)
    _append_optional_filter(where_parts, params, "operation", operation)
    _append_optional_filter(where_parts, params, "gateway_model", gateway_model)
    _append_optional_filter(where_parts, params, "provider", provider)
    _append_optional_filter(where_parts, params, "model", model)
    _append_optional_filter(where_parts, params, "upstream_key_fingerprint", upstream_key_fingerprint)
    _append_optional_filter(where_parts, params, "usage_source", usage_source)
    _append_optional_filter(where_parts, params, "x_title", x_title)
    if cost_source is not None:
        where_parts.append(f"{_COST_SOURCE_SQL} = ?")
        params.append(cost_source)
    if is_estimated is not None:
        where_parts.append("is_estimated = ?")
        params.append(1 if is_estimated else 0)
    where_clause = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    return where_clause, params


COST_UNAVAILABLE_TOP_MODELS = 5


def _coerce_usage_summary(row) -> dict:
    if row is None:
        return {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "cost": 0.0,
            "cost_saved": 0.0,
            "estimated_count": 0,
            "avg_duration_ms": None,
            "max_duration_ms": None,
            "duration_p50_ms": None,
            "duration_p95_ms": None,
            "ttft_avg_ms": None,
            "ttft_max_ms": None,
            "ttft_p50_ms": None,
            "ttft_p95_ms": None,
            "tokens_per_second": None,
            "first_attempt_requests": 0,
            "fallback_tracked_requests": 0,
        }
    return {
        "requests": int(row["requests"] or 0),
        "prompt_tokens": int(row["prompt_tokens"] or 0),
        "completion_tokens": int(row["completion_tokens"] or 0),
        "total_tokens": int(row["total_tokens"] or 0),
        "reasoning_tokens": int(row["reasoning_tokens"] or 0),
        "cached_tokens": int(row["cached_tokens"] or 0),
        "cost": float(row["cost"] or 0.0),
        "cost_saved": float(row["cost_saved"] or 0.0),
        "estimated_count": int(row["estimated_count"] or 0),
        "avg_duration_ms": row["avg_duration_ms"],
        "max_duration_ms": row["max_duration_ms"],
        "duration_p50_ms": row["duration_p50_ms"],
        "duration_p95_ms": row["duration_p95_ms"],
        "ttft_avg_ms": row["ttft_avg_ms"],
        "ttft_max_ms": row["ttft_max_ms"],
        "ttft_p50_ms": row["ttft_p50_ms"],
        "ttft_p95_ms": row["ttft_p95_ms"],
        "tokens_per_second": row["tokens_per_second"],
        "first_attempt_requests": int(row["first_attempt_requests"] or 0),
        "fallback_tracked_requests": int(row["fallback_tracked_requests"] or 0),
    }


async def _retained_summary(db, summary, start_date, end_date):
    cursor = await db.execute(
        """SELECT COALESCE(SUM(requests), 0) AS requests,
                  COALESCE(SUM(recovered_requests), 0) AS recovered_requests,
                  COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                  COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                  COALESCE(SUM(total_tokens), 0) AS total_tokens,
                  COALESCE(SUM(cost), 0) AS cost,
                  COALESCE(SUM(cost_saved), 0) AS cost_saved,
                  COALESCE(SUM(duration_ms_sum), 0) AS duration_ms_sum,
                  COALESCE(SUM(duration_count), 0) AS duration_count
           FROM usage_retained_timeline WHERE timestamp >= ? AND timestamp <= ?""",
        (_utc_isoformat(start_date), _utc_isoformat(end_date)),
    )
    retained = await cursor.fetchone()
    summary["retained_requests"] = retained["requests"]
    summary["recovered_requests"] = retained["recovered_requests"]
    for key in ("requests", "prompt_tokens", "completion_tokens", "total_tokens", "cost", "cost_saved"):
        summary[key] += retained[key]
    if retained["requests"]:
        cursor = await db.execute(
            """SELECT COALESCE(SUM(duration_ms), 0), COUNT(duration_ms)
               FROM tokens_usage WHERE timestamp >= ? AND timestamp <= ?""",
            (_utc_isoformat(start_date), _utc_isoformat(end_date)),
        )
        raw_duration, raw_count = await cursor.fetchone()
        count = raw_count + retained["duration_count"]
        summary["avg_duration_ms"] = (
            int((raw_duration + retained["duration_ms_sum"]) / count) if count else None
        )
    start_hour = start_date.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00")
    end_hour = end_date.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00")
    cursor = await db.execute(
        """SELECT EXISTS(SELECT 1 FROM usage_hourly h
           WHERE ((h.hour = ? AND julianday(?) > julianday(h.hour)) OR
                  (h.hour = ? AND julianday(?) < julianday(h.hour, '+1 hour')))
             AND h.requests > (SELECT COUNT(*) FROM tokens_usage u
                  WHERE u.timestamp >= h.hour AND u.timestamp <
                        strftime('%Y-%m-%dT%H:00:00', h.hour, '+1 hour'))
                 + COALESCE((SELECT SUM(r.requests) FROM usage_retained_timeline r
                  WHERE r.timestamp >= h.hour AND r.timestamp <
                        strftime('%Y-%m-%dT%H:00:00', h.hour, '+1 hour')), 0))""",
        (start_hour, _utc_isoformat(start_date), end_hour, _utc_isoformat(end_date)),
    )
    summary["historical_boundary_inexact"] = bool((await cursor.fetchone())[0])


async def _cost_unavailable_summary(
    db: aiosqlite.Connection,
    where_clause: str,
    params: list,
) -> dict:
    """Count of records whose model had no price, plus the top models among them.

    Read-only: cost calculation is untouched, this only counts the flag.
    """
    flagged_where = (
        f"{where_clause} AND cost_unavailable = 1"
        if where_clause
        else "WHERE cost_unavailable = 1"
    )
    cursor = await db.execute(
        f"""
        SELECT
            COALESCE(provider, 'unknown') AS provider,
            COALESCE(model, 'unknown') AS model,
            COUNT(*) AS requests
        FROM tokens_usage
        {flagged_where}
        GROUP BY provider, model
        ORDER BY requests DESC, provider ASC, model ASC
        """,
        params,
    )
    rows = [dict(row) for row in await cursor.fetchall()]
    return {
        "cost_unavailable_requests": sum(int(row["requests"]) for row in rows),
        "cost_unavailable_models": rows[:COST_UNAVAILABLE_TOP_MODELS],
    }


async def _aggregate_native_costs(
    db: aiosqlite.Connection,
    where_clause: str,
    params: list,
) -> dict[str, float]:
    native_where = (
        f"{where_clause} AND native_costs IS NOT NULL"
        if where_clause
        else "WHERE native_costs IS NOT NULL"
    )
    cursor = await db.execute(
        f"SELECT native_costs FROM tokens_usage {native_where}",
        params,
    )
    amounts_by_currency: dict[str, list[float]] = {}
    for row in await cursor.fetchall():
        raw_value = row["native_costs"]
        try:
            parsed = json.loads(raw_value)
            if not isinstance(parsed, list):
                raise ValueError("native_costs must be a JSON list")
            pairs: list[tuple[str, float]] = []
            for item in parsed:
                if (
                    not isinstance(item, (list, tuple))
                    or len(item) != 2
                    or not isinstance(item[0], str)
                    or not item[0].strip()
                    or isinstance(item[1], bool)
                    or not isinstance(item[1], (int, float))
                ):
                    raise ValueError("invalid native_costs entry")
                amount = float(item[1])
                if not math.isfinite(amount) or amount < 0:
                    raise ValueError("invalid native_costs amount")
                pairs.append((item[0], 0.0 if amount == 0.0 else amount))
        except (TypeError, ValueError, OverflowError) as exc:
            logger.warning("Skipping malformed native_costs row in tokens_usage: %s", exc)
            continue
        for currency, amount in pairs:
            amounts_by_currency.setdefault(currency, []).append(amount)
    return {
        currency: math.fsum(amounts)
        for currency, amounts in sorted(amounts_by_currency.items())
    }


def validate_usage_records_pagination(limit: int, offset: int) -> tuple[int, int]:
    if limit < 0 or limit > MAX_USAGE_RECORDS_LIMIT:
        raise ValueError(f"Invalid limit. Must be between 0 and {MAX_USAGE_RECORDS_LIMIT}.")
    if offset < 0:
        raise ValueError("Invalid offset. Must be greater than or equal to 0.")
    return limit, offset


class UsageAnalyticsMixin:
    """Async read-side analytics; the host class must set ``self.db_path``."""

    # ------------------------------------------------------------------
    # Reads — async via aiosqlite
    # ------------------------------------------------------------------

    async def get_latest_usage_records(
        self,
        limit: int = 25,
        offset: int = 0,
        *,
        api_key_id: int | None = None,
        provider: str | None = None,
        model: str | None = None,
        operation: str | None = None,
        request_id: str | None = None,
        since: str | None = None,
    ):
        limit, offset = validate_usage_records_pagination(limit, offset)
        where, params = _build_usage_records_where(
            api_key_id=api_key_id,
            provider=provider,
            model=model,
            operation=operation,
            request_id=request_id,
            since=since,
        )
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row
                query_params = [*params, limit, offset]
                query = f"""
                SELECT
                    id, timestamp, duration_ms, prompt_tokens, completion_tokens,
                    total_tokens, reasoning_tokens, cached_tokens, cost,
                    gateway_model, operation, model, provider, request_id,
                    is_estimated, usage_source, cost_saved, api_key_id,
                    upstream_key_fingerprint, x_title, native_costs,
                    ttft_ms, fallback_depth, cost_unavailable,
                    client_ip, client_user_agent,
                    {_COST_SOURCE_SQL} AS cost_source
                FROM tokens_usage
                {where}
                ORDER BY timestamp DESC
                LIMIT ? OFFSET ?
                """
                cursor = await db.execute(query, query_params)
                rows = await cursor.fetchall()
                results = [dict(row) for row in rows]
                for record in results:
                    native_costs = record.pop("native_costs")
                    if native_costs is not None:
                        record["native_costs"] = dict(json.loads(native_costs))
                logger.debug("Retrieved %d latest token usage records (limit=%d, offset=%d).", len(results), limit, offset)
                return results
        except Exception as e:
            logger.error("Error retrieving latest token usage records: %s", e)
            return []

    async def get_usage_records_totals(
        self,
        *,
        api_key_id: int | None = None,
        provider: str | None = None,
        model: str | None = None,
        operation: str | None = None,
        request_id: str | None = None,
        since: str | None = None,
    ) -> dict:
        """Итоги по всем записям фильтра (не только по странице)."""
        where, params = _build_usage_records_where(
            api_key_id=api_key_id,
            provider=provider,
            model=model,
            operation=operation,
            request_id=request_id,
            since=since,
        )
        async with aiosqlite.connect(self.db_path) as db:
            for pragma in RUNTIME_PRAGMAS:
                await db.execute(pragma)
            cursor = await db.execute(
                f"""
                SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0),
                       COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost), 0),
                       AVG(duration_ms)
                FROM tokens_usage{where}
                """,
                params,
            )
            row = await cursor.fetchone()
        return {
            "count": row[0],
            "prompt_tokens": row[1],
            "completion_tokens": row[2],
            "cost": row[3],
            "avg_duration_ms": None if row[4] is None else round(row[4]),
        }

    async def get_total_records_count(
        self,
        *,
        api_key_id: int | None = None,
        provider: str | None = None,
        model: str | None = None,
        operation: str | None = None,
        request_id: str | None = None,
        since: str | None = None,
    ):
        where, params = _build_usage_records_where(
            api_key_id=api_key_id,
            provider=provider,
            model=model,
            operation=operation,
            request_id=request_id,
            since=since,
        )
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                cursor = await db.execute(
                    f"SELECT COUNT(*) FROM tokens_usage{where}",
                    params,
                )
                row = await cursor.fetchone()
                count = row[0]
                logger.debug("Total number of token usage records: %d", count)
                return count
        except Exception as e:
            logger.error("Error retrieving total token usage records count: %s", e)
            return 0

    async def get_aggregated_usage(
        self,
        period: str,
        start_date: datetime = None,
        end_date: datetime = None,
        *,
        api_key_id: int | None = None,
    ):
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row

                date_format = _period_date_format(period)

                where_parts: list[str] = [
                    "gateway_model IS NOT NULL",
                    "provider IS NOT NULL",
                    "model IS NOT NULL",
                ]
                params: list = []
                if start_date:
                    where_parts.append("timestamp >= ?")
                    params.append(_utc_isoformat(start_date))
                if end_date:
                    where_parts.append("timestamp <= ?")
                    params.append(_utc_isoformat(end_date))
                if api_key_id is not None:
                    where_parts.append("api_key_id = ?")
                    params.append(api_key_id)
                where_clause = (" WHERE " + " AND ".join(where_parts)) if where_parts else ""

                query = f"""
                SELECT
                    strftime('{date_format}', timestamp) as time_period,
                    gateway_model, operation, provider, model,
                    SUM(prompt_tokens) as prompt_tokens,
                    SUM(completion_tokens) as completion_tokens,
                    SUM(total_tokens) as total_tokens,
                    SUM(reasoning_tokens) as reasoning_tokens,
                    SUM(cached_tokens) as cached_tokens,
                    SUM(cost) as cost,
                    SUM(cost_saved) as cost_saved,
                    SUM(is_estimated) as estimated_count,
                    COUNT(*) as count
                FROM tokens_usage
                {where_clause}
                GROUP BY time_period, gateway_model, operation, provider, model
                ORDER BY time_period DESC, gateway_model ASC, operation ASC, provider ASC, model ASC
                """
                cursor = await db.execute(query, params)
                rows = await cursor.fetchall()
                results = [dict(row) for row in rows]
                logger.debug("Retrieved aggregated token usage for period '%s'. Records found: %d", period, len(results))
                return results
        except ValueError:
            raise
        except Exception as e:
            logger.error("Error retrieving aggregated token usage for period '%s': %s", period, e)
            return []

    async def get_dashboard_usage(
        self,
        period: str,
        start_date: datetime,
        end_date: datetime,
        *,
        api_key_id: int | None = None,
        api_key_unattributed: bool = False,
        operation: str | None = None,
        gateway_model: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        upstream_key_fingerprint: str | None = None,
        usage_source: str | None = None,
        is_estimated: bool | None = None,
        cost_source: str | None = None,
        x_title: str | None = None,
        recent_limit: int = 10,
    ) -> dict:
        """Return usage aggregates for the analytics dashboard.

        Unlike the legacy aggregate endpoint, this intentionally keeps rows
        with incomplete routing fields and groups missing values as ``unknown``.
        """
        recent_limit, _ = validate_usage_records_pagination(recent_limit, 0)
        date_format = _period_date_format(period)
        where_clause, params = _build_usage_where(
            start_date=start_date,
            end_date=end_date,
            api_key_id=api_key_id,
            api_key_unattributed=api_key_unattributed,
            operation=operation,
            gateway_model=gateway_model,
            provider=provider,
            model=model,
            upstream_key_fingerprint=upstream_key_fingerprint,
            usage_source=usage_source,
            is_estimated=is_estimated,
            cost_source=cost_source,
            x_title=x_title,
        )

        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row

                cursor = await db.execute(
                    f"""
                    WITH filtered AS (
                        SELECT
                            prompt_tokens,
                            completion_tokens,
                            total_tokens,
                            reasoning_tokens,
                            cached_tokens,
                            cost,
                            cost_saved,
                            is_estimated,
                            duration_ms,
                            ttft_ms,
                            fallback_depth
                        FROM tokens_usage
                        {where_clause}
                    ),
                    duration_ranked AS (
                        SELECT
                            duration_ms,
                            ROW_NUMBER() OVER (ORDER BY duration_ms) AS rn,
                            COUNT(*) OVER () AS cnt
                        FROM filtered
                        WHERE duration_ms IS NOT NULL
                    ),
                    ttft_ranked AS (
                        SELECT
                            ttft_ms,
                            ROW_NUMBER() OVER (ORDER BY ttft_ms) AS rn,
                            COUNT(*) OVER () AS cnt
                        FROM filtered
                        WHERE ttft_ms IS NOT NULL
                    )
                    SELECT
                        COUNT(*) as requests,
                        COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                        COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                        COALESCE(SUM(total_tokens), 0) as total_tokens,
                        COALESCE(SUM(reasoning_tokens), 0) as reasoning_tokens,
                        COALESCE(SUM(cached_tokens), 0) as cached_tokens,
                        COALESCE(SUM(cost), 0.0) as cost,
                        COALESCE(SUM(cost_saved), 0.0) as cost_saved,
                        COALESCE(SUM(is_estimated), 0) as estimated_count,
                        CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms,
                        MAX(duration_ms) as max_duration_ms,
                        (
                            SELECT duration_ms FROM duration_ranked
                            WHERE rn = CAST((cnt * 50 + 99) / 100 AS INTEGER)
                        ) as duration_p50_ms,
                        (
                            SELECT duration_ms FROM duration_ranked
                            WHERE rn = CAST((cnt * 95 + 99) / 100 AS INTEGER)
                        ) as duration_p95_ms,
                        CAST(AVG(ttft_ms) AS INTEGER) as ttft_avg_ms,
                        MAX(ttft_ms) as ttft_max_ms,
                        (
                            SELECT ttft_ms FROM ttft_ranked
                            WHERE rn = CAST((cnt * 50 + 99) / 100 AS INTEGER)
                        ) as ttft_p50_ms,
                        (
                            SELECT ttft_ms FROM ttft_ranked
                            WHERE rn = CAST((cnt * 95 + 99) / 100 AS INTEGER)
                        ) as ttft_p95_ms,
                        {_TOKENS_PER_SECOND_SQL} as tokens_per_second,
                        COALESCE(SUM(CASE WHEN fallback_depth = 0 THEN 1 ELSE 0 END), 0)
                            as first_attempt_requests,
                        COUNT(fallback_depth) as fallback_tracked_requests
                    FROM filtered
                    """,
                    params,
                )
                summary = _coerce_usage_summary(await cursor.fetchone())
                native_costs = await _aggregate_native_costs(db, where_clause, params)
                if native_costs:
                    summary["native_costs"] = native_costs
                summary.update(await _cost_unavailable_summary(db, where_clause, params))

                unfiltered = not any(
                    [
                        api_key_id is not None,
                        api_key_unattributed,
                        operation,
                        gateway_model,
                        provider,
                        model,
                        upstream_key_fingerprint,
                        usage_source,
                        is_estimated is not None,
                        cost_source is not None,
                        x_title,
                    ]
                )
                if unfiltered:
                    # usage_hourly ⊇ raw rows (transactional upsert + startup
                    # backfill), so the unscoped timeline survives the raw-row
                    # retention pruning and covers the long ranges.
                    await _retained_summary(db, summary, start_date, end_date)
                    cursor = await db.execute(
                        f"""
                        WITH boundaries AS (
                            SELECT h.hour FROM usage_hourly h
                            WHERE (h.hour IN (?, ?) AND h.requests = (
                                SELECT COUNT(*) FROM tokens_usage u
                                WHERE u.timestamp >= h.hour
                                  AND u.timestamp < strftime('%Y-%m-%dT%H:00:00', h.hour, '+1 hour')
                            ) + COALESCE((SELECT SUM(r.requests) FROM usage_retained_timeline r
                                WHERE r.timestamp >= h.hour
                                  AND r.timestamp < strftime('%Y-%m-%dT%H:00:00', h.hour, '+1 hour')), 0))
                            OR (h.hour >= ? AND h.hour <= ? AND h.requests < (
                                SELECT COUNT(*) FROM tokens_usage u WHERE u.timestamp >= h.hour
                                  AND u.timestamp < strftime('%Y-%m-%dT%H:00:00', h.hour, '+1 hour')
                            ) + COALESCE((SELECT SUM(r.requests) FROM usage_retained_timeline r
                                WHERE r.timestamp >= h.hour
                                  AND r.timestamp < strftime('%Y-%m-%dT%H:00:00', h.hour, '+1 hour')), 0))
                        ), selected AS (
                            SELECT hour AS timestamp, requests, total_tokens, cost, cost_saved,
                                   duration_ms_sum, duration_count
                            FROM usage_hourly
                            WHERE hour >= ? AND hour <= ?
                              AND hour NOT IN (SELECT hour FROM boundaries)
                            UNION ALL
                            SELECT u.timestamp, 1, u.total_tokens, u.cost, u.cost_saved,
                                   COALESCE(u.duration_ms, 0), u.duration_ms IS NOT NULL
                            FROM boundaries b JOIN tokens_usage u
                              ON u.timestamp >= b.hour
                             AND u.timestamp < strftime('%Y-%m-%dT%H:00:00', b.hour, '+1 hour')
                            WHERE u.timestamp >= ? AND u.timestamp <= ?
                            UNION ALL
                            SELECT r.timestamp, r.requests, r.total_tokens, r.cost, r.cost_saved,
                                   r.duration_ms_sum, r.duration_count
                            FROM boundaries b JOIN usage_retained_timeline r
                              ON r.timestamp >= b.hour
                             AND r.timestamp < strftime('%Y-%m-%dT%H:00:00', b.hour, '+1 hour')
                            WHERE r.timestamp >= ? AND r.timestamp <= ?
                            UNION ALL
                            SELECT r.timestamp, r.requests, r.total_tokens, r.cost, r.cost_saved,
                                   r.duration_ms_sum, r.duration_count
                            FROM usage_retained_timeline r
                            WHERE r.timestamp >= ? AND r.timestamp <= ?
                              AND NOT EXISTS (SELECT 1 FROM usage_hourly h
                                  WHERE h.hour = strftime('%Y-%m-%dT%H:00:00', r.timestamp))
                        )
                        SELECT strftime('{date_format}', timestamp) AS time_period,
                               SUM(requests) AS requests, COALESCE(SUM(total_tokens), 0) AS total_tokens,
                               COALESCE(SUM(cost), 0.0) AS cost,
                               COALESCE(SUM(cost_saved), 0.0) AS cost_saved,
                               CAST(SUM(duration_ms_sum) * 1.0 / NULLIF(SUM(duration_count), 0) AS INTEGER)
                                   AS avg_duration_ms
                        FROM selected GROUP BY time_period ORDER BY time_period ASC
                        """,
                        (
                            start_date.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00"),
                            end_date.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00"),
                            start_date.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00"),
                            end_date.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00"),
                            start_date.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00"),
                            end_date.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00"),
                            _utc_isoformat(start_date), _utc_isoformat(end_date),
                            _utc_isoformat(start_date), _utc_isoformat(end_date),
                            _utc_isoformat(start_date), _utc_isoformat(end_date),
                        ),
                    )
                else:
                    cursor = await db.execute(
                        f"""
                        SELECT
                            strftime('{date_format}', timestamp) as time_period,
                            COUNT(*) as requests,
                            COALESCE(SUM(total_tokens), 0) as total_tokens,
                            COALESCE(SUM(cost), 0.0) as cost,
                            COALESCE(SUM(cost_saved), 0.0) as cost_saved,
                            CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms
                        FROM tokens_usage
                        {where_clause}
                        GROUP BY time_period
                        ORDER BY time_period ASC
                        """,
                        params,
                    )
                series = [dict(row) for row in await cursor.fetchall()]

                async def grouped(label_sql: str, select_sql: str = "") -> list[dict]:
                    cursor = await db.execute(
                        f"""
                        SELECT
                            {label_sql} as label
                            {select_sql},
                            COUNT(*) as requests,
                            COALESCE(SUM(total_tokens), 0) as total_tokens,
                            COALESCE(SUM(cost), 0.0) as cost,
                            COALESCE(SUM(cost_saved), 0.0) as cost_saved,
                            COALESCE(SUM(is_estimated), 0) as estimated_count,
                            CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms,
                            {_TOKENS_PER_SECOND_SQL} as tokens_per_second
                        FROM tokens_usage
                        {where_clause}
                        GROUP BY label
                        ORDER BY requests DESC, label ASC
                        LIMIT 20
                        """,
                        params,
                    )
                    return [dict(row) for row in await cursor.fetchall()]

                breakdowns = {
                    "operations": await grouped("COALESCE(operation, 'unknown')"),
                    "gateway_models": await grouped("COALESCE(gateway_model, 'unknown')"),
                    "providers": await grouped("COALESCE(provider, 'unknown')"),
                    "resolved_targets": await grouped(
                        "COALESCE(provider, 'unknown') || ' / ' || COALESCE(model, 'unknown')",
                        ", COALESCE(provider, 'unknown') as provider, COALESCE(model, 'unknown') as model",
                    ),
                    "api_keys": await grouped("COALESCE(CAST(api_key_id AS TEXT), 'unattributed')"),
                    "upstream_keys": await grouped("COALESCE(upstream_key_fingerprint, 'unknown')"),
                    "x_titles": await grouped("COALESCE(x_title, 'unknown')"),
                }

                cursor = await db.execute(
                    f"""
                    WITH filtered AS (SELECT * FROM tokens_usage {where_clause}),
                    costs AS (
                        SELECT COALESCE(c.provider, 'unknown') AS label, c.cost_usd AS cost
                        FROM filtered u JOIN accounting_event_components c
                            ON c.event_id = u.accounting_event_id
                        UNION ALL
                        SELECT COALESCE(u.provider, 'unknown'), u.cost
                        FROM filtered u
                        WHERE NOT EXISTS (
                            SELECT 1 FROM accounting_event_components c
                            WHERE c.event_id = u.accounting_event_id
                        )
                    )
                    SELECT label, COALESCE(SUM(cost), 0.0) AS cost
                    FROM (
                        SELECT * FROM costs
                        UNION ALL
                        SELECT provider, cost FROM usage_retained_provider_costs
                        WHERE timestamp >= ? AND timestamp <= ? AND ?
                    ) GROUP BY label ORDER BY cost DESC, label ASC LIMIT 20
                    """,
                    [*params, _utc_isoformat(start_date), _utc_isoformat(end_date), unfiltered],
                )
                breakdowns["provider_costs"] = [dict(row) for row in await cursor.fetchall()]

                # Per-provider latency: TTFT average plus nearest-rank p95 of
                # the full duration, merged into the providers breakdown rows.
                ttft_where = (
                    f"{where_clause} AND ttft_ms IS NOT NULL"
                    if where_clause
                    else "WHERE ttft_ms IS NOT NULL"
                )
                cursor = await db.execute(
                    f"""
                    SELECT
                        COALESCE(provider, 'unknown') as label,
                        CAST(AVG(ttft_ms) AS INTEGER) as ttft_avg_ms
                    FROM tokens_usage
                    {ttft_where}
                    GROUP BY label
                    """,
                    params,
                )
                provider_ttft = {row["label"]: row["ttft_avg_ms"] for row in await cursor.fetchall()}

                duration_where = (
                    f"{where_clause} AND duration_ms IS NOT NULL"
                    if where_clause
                    else "WHERE duration_ms IS NOT NULL"
                )
                cursor = await db.execute(
                    f"""
                    WITH provider_ranked AS (
                        SELECT
                            COALESCE(provider, 'unknown') as label,
                            duration_ms,
                            ROW_NUMBER() OVER (
                                PARTITION BY COALESCE(provider, 'unknown')
                                ORDER BY duration_ms
                            ) as rn,
                            COUNT(*) OVER (
                                PARTITION BY COALESCE(provider, 'unknown')
                            ) as cnt
                        FROM tokens_usage
                        {duration_where}
                    )
                    SELECT label, duration_ms as duration_p95_ms
                    FROM provider_ranked
                    WHERE rn = CAST((cnt * 95 + 99) / 100 AS INTEGER)
                    """,
                    params,
                )
                provider_p95 = {row["label"]: row["duration_p95_ms"] for row in await cursor.fetchall()}

                for row in breakdowns["providers"]:
                    row["ttft_avg_ms"] = provider_ttft.get(row["label"])
                    row["duration_p95_ms"] = provider_p95.get(row["label"])

                cursor = await db.execute(
                    f"""
                    SELECT
                        id, timestamp, duration_ms, prompt_tokens, completion_tokens,
                        total_tokens, reasoning_tokens, cached_tokens, cost,
                        gateway_model, operation, model, provider, request_id,
                        is_estimated, usage_source, cost_saved, api_key_id,
                        upstream_key_fingerprint, x_title, client_ip,
                        client_user_agent, fallback_depth
                    FROM tokens_usage
                    {where_clause}
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    params + [recent_limit],
                )
                recent_records = [dict(row) for row in await cursor.fetchall()]

                return {
                    "summary": summary,
                    "series": series,
                    "breakdowns": breakdowns,
                    "recent_records": recent_records,
                }
        except ValueError:
            raise
        except Exception as e:
            logger.error("Error retrieving analytics usage dashboard data: %s", e)
            return {
                "summary": _coerce_usage_summary(None),
                "series": [],
                "breakdowns": {
                    "operations": [],
                    "gateway_models": [],
                    "providers": [],
                    "resolved_targets": [],
                    "api_keys": [],
                    "upstream_keys": [],
                    "x_titles": [],
                },
                "recent_records": [],
            }

    async def get_dashboard_usage_summary(
        self,
        start_date: datetime,
        end_date: datetime,
        *,
        api_key_id: int | None = None,
        api_key_unattributed: bool = False,
        operation: str | None = None,
        gateway_model: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        upstream_key_fingerprint: str | None = None,
        usage_source: str | None = None,
        is_estimated: bool | None = None,
        cost_source: str | None = None,
        x_title: str | None = None,
    ) -> dict:
        """Return only the usage summary row for a time window (1 SQL query)."""
        where_clause, params = _build_usage_where(
            start_date=start_date,
            end_date=end_date,
            api_key_id=api_key_id,
            api_key_unattributed=api_key_unattributed,
            operation=operation,
            gateway_model=gateway_model,
            provider=provider,
            model=model,
            upstream_key_fingerprint=upstream_key_fingerprint,
            usage_source=usage_source,
            is_estimated=is_estimated,
            cost_source=cost_source,
            x_title=x_title,
        )
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row
                cursor = await db.execute(
                    f"""
                    WITH filtered AS (
                        SELECT
                            prompt_tokens,
                            completion_tokens,
                            total_tokens,
                            reasoning_tokens,
                            cached_tokens,
                            cost,
                            cost_saved,
                            is_estimated,
                            duration_ms,
                            ttft_ms,
                            fallback_depth
                        FROM tokens_usage
                        {where_clause}
                    ),
                    duration_ranked AS (
                        SELECT
                            duration_ms,
                            ROW_NUMBER() OVER (ORDER BY duration_ms) AS rn,
                            COUNT(*) OVER () AS cnt
                        FROM filtered
                        WHERE duration_ms IS NOT NULL
                    ),
                    ttft_ranked AS (
                        SELECT
                            ttft_ms,
                            ROW_NUMBER() OVER (ORDER BY ttft_ms) AS rn,
                            COUNT(*) OVER () AS cnt
                        FROM filtered
                        WHERE ttft_ms IS NOT NULL
                    )
                    SELECT
                        COUNT(*) as requests,
                        COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                        COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                        COALESCE(SUM(total_tokens), 0) as total_tokens,
                        COALESCE(SUM(reasoning_tokens), 0) as reasoning_tokens,
                        COALESCE(SUM(cached_tokens), 0) as cached_tokens,
                        COALESCE(SUM(cost), 0.0) as cost,
                        COALESCE(SUM(cost_saved), 0.0) as cost_saved,
                        COALESCE(SUM(is_estimated), 0) as estimated_count,
                        CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms,
                        MAX(duration_ms) as max_duration_ms,
                        (
                            SELECT duration_ms FROM duration_ranked
                            WHERE rn = CAST((cnt * 50 + 99) / 100 AS INTEGER)
                        ) as duration_p50_ms,
                        (
                            SELECT duration_ms FROM duration_ranked
                            WHERE rn = CAST((cnt * 95 + 99) / 100 AS INTEGER)
                        ) as duration_p95_ms,
                        CAST(AVG(ttft_ms) AS INTEGER) as ttft_avg_ms,
                        MAX(ttft_ms) as ttft_max_ms,
                        (
                            SELECT ttft_ms FROM ttft_ranked
                            WHERE rn = CAST((cnt * 50 + 99) / 100 AS INTEGER)
                        ) as ttft_p50_ms,
                        (
                            SELECT ttft_ms FROM ttft_ranked
                            WHERE rn = CAST((cnt * 95 + 99) / 100 AS INTEGER)
                        ) as ttft_p95_ms,
                        {_TOKENS_PER_SECOND_SQL} as tokens_per_second,
                        COALESCE(SUM(CASE WHEN fallback_depth = 0 THEN 1 ELSE 0 END), 0)
                            as first_attempt_requests,
                        COUNT(fallback_depth) as fallback_tracked_requests
                    FROM filtered
                    """,
                    params,
                )
                summary = _coerce_usage_summary(await cursor.fetchone())
                native_costs = await _aggregate_native_costs(db, where_clause, params)
                if native_costs:
                    summary["native_costs"] = native_costs
                summary.update(await _cost_unavailable_summary(db, where_clause, params))
                if not any((api_key_id is not None, api_key_unattributed, operation, gateway_model,
                            provider, model, upstream_key_fingerprint, usage_source,
                            is_estimated is not None, cost_source is not None, x_title)):
                    await _retained_summary(db, summary, start_date, end_date)
                return summary
        except Exception as e:
            logger.error("Error retrieving analytics usage summary data: %s", e)
            return _coerce_usage_summary(None)

    async def get_lifetime_totals(self) -> dict | None:
        """Return the all-time counters that survive raw-row retention pruning."""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row
                cursor = await db.execute(
                    """
                    SELECT requests, prompt_tokens, completion_tokens, total_tokens,
                           cost, cost_saved, first_event_at
                    FROM usage_lifetime
                    WHERE id = 1
                    """
                )
                row = await cursor.fetchone()
                return dict(row) if row is not None else None
        except Exception as e:
            logger.error("Error retrieving lifetime usage totals: %s", e)
            return None

    async def get_dashboard_filter_options(
        self,
        start_date: datetime,
        end_date: datetime,
        *,
        api_key_id: int | None = None,
        api_key_unattributed: bool = False,
    ) -> dict[str, list[str]]:
        where_clause, params = _build_usage_where(
            start_date=start_date,
            end_date=end_date,
            api_key_id=api_key_id,
            api_key_unattributed=api_key_unattributed,
        )
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)

                async def distinct_values(column: str) -> list[str]:
                    if where_clause:
                        query = f"""
                        SELECT DISTINCT {column}
                        FROM tokens_usage
                        {where_clause}
                        AND {column} IS NOT NULL
                        ORDER BY {column} ASC
                        LIMIT 200
                        """
                    else:
                        query = f"""
                        SELECT DISTINCT {column}
                        FROM tokens_usage
                        WHERE {column} IS NOT NULL
                        ORDER BY {column} ASC
                        LIMIT 200
                        """
                    cursor = await db.execute(query, params)
                    return [str(row[0]) for row in await cursor.fetchall() if row[0]]

                return {
                    "operations": await distinct_values("operation"),
                    "gateway_models": await distinct_values("gateway_model"),
                    "providers": await distinct_values("provider"),
                    "models": await distinct_values("model"),
                    "upstream_keys": await distinct_values("upstream_key_fingerprint"),
                    "usage_sources": await distinct_values("usage_source"),
                    "x_titles": await distinct_values("x_title"),
                }
        except Exception as e:
            logger.error("Error retrieving analytics filter options: %s", e)
            return {
                "operations": [],
                "gateway_models": [],
                "providers": [],
                "models": [],
                "upstream_keys": [],
                "usage_sources": [],
                "x_titles": [],
            }
