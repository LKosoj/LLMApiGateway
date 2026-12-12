import sqlite3
import os
import logging
from collections.abc import Iterable
from datetime import datetime, timedelta, UTC

import aiosqlite

from ..config.paths import resolve_db_dir
from .write_batcher import RUNTIME_PRAGMAS, WriteBatcher, apply_runtime_pragmas

MAX_FALLBACK_RECORDS_LIMIT = 100
_CLEANUP_BATCH_SIZE = 2000
logger = logging.getLogger(__name__)

INSERT_EVENT_SQL = """
INSERT INTO fallback_events
(timestamp, request_id, gateway_model, attempt_number, provider, model,
 success, error_type, error_message, duration_ms, operation, api_key_id,
 upstream_key_fingerprint, x_title, cost_usd)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _utc_isoformat(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=UTC)
    else:
        value = value.astimezone(UTC)
    return value.isoformat()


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


def _append_optional_filter(where_parts: list[str], params: list, column: str, value: str | None) -> None:
    if value:
        where_parts.append(f"{column} = ?")
        params.append(value)


def _like_pattern(value: str) -> str:
    escaped = value.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _build_fallback_where(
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
    error_type: str | None = None,
    success: bool | None = None,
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
    _append_optional_filter(where_parts, params, "error_type", error_type)
    if success is not None:
        where_parts.append("success = ?")
        params.append(1 if success else 0)
    where_clause = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    return where_clause, params


def validate_fallback_records_pagination(limit: int, offset: int) -> tuple[int, int]:
    if limit < 0 or limit > MAX_FALLBACK_RECORDS_LIMIT:
        raise ValueError(f"Invalid limit. Must be between 0 and {MAX_FALLBACK_RECORDS_LIMIT}.")
    if offset < 0:
        raise ValueError("Invalid offset. Must be greater than or equal to 0.")
    return limit, offset


class FallbackEventsDB:
    def __init__(self, db_filename: str = "tokens_usage.db", write_batcher: WriteBatcher | None = None):
        db_dir = resolve_db_dir(__file__)
        db_path = db_dir / db_filename

        os.makedirs(db_dir, exist_ok=True)

        self.db_path = db_path
        self._batcher = write_batcher
        self._init_db()

    def set_batcher(self, batcher: WriteBatcher) -> None:
        self._batcher = batcher

    # ------------------------------------------------------------------
    # Schema init (sync — runs before event loop)
    # ------------------------------------------------------------------

    def _init_db(self):
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            conn.execute("PRAGMA journal_mode=WAL")
            apply_runtime_pragmas(conn)
            cursor = conn.cursor()

            cursor.execute('''
            CREATE TABLE IF NOT EXISTS fallback_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                request_id TEXT NOT NULL,
                gateway_model TEXT NOT NULL,
                attempt_number INTEGER NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                success INTEGER NOT NULL DEFAULT 0,
                error_type TEXT,
                error_message TEXT,
                duration_ms INTEGER NOT NULL DEFAULT 0,
                operation TEXT,
                api_key_id INTEGER,
                upstream_key_fingerprint TEXT,
                x_title TEXT,
                cost_usd REAL
            )
            ''')

            cursor.execute("PRAGMA table_info(fallback_events)")
            existing_columns = {row[1] for row in cursor.fetchall()}
            if "operation" not in existing_columns:
                cursor.execute("ALTER TABLE fallback_events ADD COLUMN operation TEXT")
            if "api_key_id" not in existing_columns:
                cursor.execute("ALTER TABLE fallback_events ADD COLUMN api_key_id INTEGER")
            if "upstream_key_fingerprint" not in existing_columns:
                cursor.execute("ALTER TABLE fallback_events ADD COLUMN upstream_key_fingerprint TEXT")
            if "x_title" not in existing_columns:
                cursor.execute("ALTER TABLE fallback_events ADD COLUMN x_title TEXT")

            if "cost_usd" not in existing_columns:
                cursor.execute("ALTER TABLE fallback_events ADD COLUMN cost_usd REAL")

            cursor.execute("DROP INDEX IF EXISTS idx_fallback_events_timestamp")

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_fallback_events_request_id
            ON fallback_events (request_id)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_fallback_events_provider_model_key
            ON fallback_events (provider, model, upstream_key_fingerprint)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_fallback_events_timestamp_key
            ON fallback_events (timestamp, api_key_id)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_fallback_events_api_key_timestamp
            ON fallback_events (api_key_id, timestamp DESC)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_fallback_events_api_key_request_attempt
            ON fallback_events (api_key_id, request_id, attempt_number)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_fallback_events_success_timestamp
            ON fallback_events (success, timestamp DESC)
            ''')

            conn.commit()
            logger.info("Fallback events table initialized at %s", self.db_path)
        except Exception as e:
            logger.error("Error initializing fallback events table: %s", e)
            if conn:
                conn.rollback()
            raise
        finally:
            if conn:
                conn.close()

    # ------------------------------------------------------------------
    # Writes — fire-and-forget via WriteBatcher (thread-safe, sync)
    # ------------------------------------------------------------------

    def insert_event(
        self,
        request_id: str,
        gateway_model: str,
        attempt_number: int,
        provider: str,
        model: str,
        success: bool,
        error_type: str | None,
        error_message: str | None,
        duration_ms: int,
        operation: str | None = None,
        api_key_id: int | None = None,
        upstream_key_fingerprint: str | None = None,
        x_title: str | None = None,
        cost_usd: float | None = None,
    ) -> None:
        timestamp = datetime.now(UTC).isoformat()
        params = (
            timestamp,
            request_id,
            gateway_model,
            attempt_number,
            provider,
            model,
            1 if success else 0,
            error_type,
            error_message[:500] if error_message else None,
            duration_ms,
            operation,
            api_key_id,
            upstream_key_fingerprint,
            x_title,
            cost_usd,
        )
        if self._batcher is not None:
            self._batcher.enqueue(INSERT_EVENT_SQL, params)
        else:
            self._insert_sync(params)

    def _insert_sync(self, params: tuple) -> None:
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            apply_runtime_pragmas(conn)
            conn.execute(INSERT_EVENT_SQL, params)
            conn.commit()
        except Exception as e:
            logger.error("Error inserting fallback event: %s", e)
            if conn:
                conn.rollback()
        finally:
            if conn:
                conn.close()

    # ------------------------------------------------------------------
    # Reads — async via aiosqlite
    # ------------------------------------------------------------------

    async def get_aggregated_stats(
        self,
        period: str,
        start_date: datetime = None,
        end_date: datetime = None,
        *,
        api_key_id: int | None = None,
        api_key_unattributed: bool = False,
        operation: str | None = None,
        gateway_model: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        error_type: str | None = None,
    ):
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row

                date_format = _period_date_format(period)
                where_clause, params = _build_fallback_where(
                    start_date=start_date,
                    end_date=end_date,
                    api_key_id=api_key_id,
                    api_key_unattributed=api_key_unattributed,
                    operation=operation,
                    gateway_model=gateway_model,
                    provider=provider,
                    model=model,
                    error_type=error_type,
                    success=False,
                )

                query = f"""
                SELECT
                    strftime('{date_format}', timestamp) as time_period,
                    COALESCE(operation, 'chat') as operation,
                    gateway_model, provider, model, error_type,
                    COUNT(*) as count,
                    CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms
                FROM fallback_events
                {where_clause}
                GROUP BY time_period, COALESCE(operation, 'chat'), gateway_model, provider, model, error_type
                ORDER BY time_period DESC, count DESC
                """
                cursor = await db.execute(query, params)
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]
        except ValueError:
            raise
        except Exception as e:
            logger.error("Error retrieving aggregated fallback stats: %s", e)
            return []

    async def get_request_attempts(
        self,
        request_id: str,
        *,
        api_key_id: int | None = None,
    ) -> list[dict]:
        """Все попытки одного запроса по порядку; api_key_id ограничивает выборку своим ключом."""
        where_parts = ["request_id = ?"]
        params: list = [request_id]
        if api_key_id is not None:
            where_parts.append("api_key_id = ?")
            params.append(api_key_id)
        async with aiosqlite.connect(self.db_path) as db:
            for pragma in RUNTIME_PRAGMAS:
                await db.execute(pragma)
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                f"""
                SELECT attempt_number, timestamp, gateway_model, provider, model,
                       success, error_type, error_message, duration_ms, operation,
                       upstream_key_fingerprint, cost_usd
                FROM fallback_events
                WHERE {" AND ".join(where_parts)}
                ORDER BY attempt_number, id
                """,
                params,
            )
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_failed_requests(
        self,
        limit: int = 25,
        offset: int = 0,
        *,
        since: str | None = None,
        api_key_id: int | None = None,
        operation: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        request_id: str | None = None,
        exclude_request_ids: Iterable[str] = (),
    ) -> tuple[list[dict], int]:
        """Запросы, у которых ни одна попытка не удалась; одна строка на request_id.

        since режет попытки в WHERE (индекс по timestamp): успешная попытка всегда последняя,
        поэтому отсечённые ранние попытки не могут «спасти» запрос. Платим тем, что у запроса
        на границе окна attempts/first_timestamp считаются только по попыткам внутри окна.
        exclude_request_ids — выполняющиеся сейчас запросы: итог у них ещё не известен.
        """
        limit, offset = validate_fallback_records_pagination(limit, offset)
        where_parts: list[str] = []
        params: list = []
        if api_key_id is not None:
            where_parts.append("api_key_id = ?")
            params.append(api_key_id)
        _append_optional_filter(where_parts, params, "operation", operation)
        request_id_term = request_id.strip() if request_id else ""
        if request_id_term:
            where_parts.append("LOWER(request_id) LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(request_id_term))
        if since:
            where_parts.append("timestamp >= ?")
            params.append(since)
        excluded = [rid for rid in exclude_request_ids if rid]
        if excluded:
            where_parts.append(f"request_id NOT IN ({','.join('?' * len(excluded))})")
            params.extend(excluded)
        having_parts = ["SUM(success) = 0"]
        having_params: list = []
        provider_term = provider.strip() if provider else ""
        if provider_term:
            having_parts.append(
                "MAX(CASE WHEN LOWER(COALESCE(provider, '')) LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END) = 1"
            )
            having_params.append(_like_pattern(provider_term))
        model_term = model.strip() if model else ""
        if model_term:
            pattern = _like_pattern(model_term)
            having_parts.append(
                "MAX(CASE WHEN LOWER(COALESCE(model, '')) LIKE ? ESCAPE '\\' "
                "OR LOWER(COALESCE(gateway_model, '')) LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END) = 1"
            )
            having_params.extend([pattern, pattern])
        where_clause = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
        # Без подсказки планировщик идёт полным проходом по индексу request_id и игнорирует since.
        index_hint = "INDEXED BY idx_fallback_events_timestamp_key" if since else ""
        having_clause = "HAVING " + " AND ".join(having_parts)
        query_params = params + having_params
        async with aiosqlite.connect(self.db_path) as db:
            for pragma in RUNTIME_PRAGMAS:
                await db.execute(pragma)
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT request_id FROM fallback_events {index_hint}
                    {where_clause}
                    GROUP BY request_id
                    {having_clause}
                )
                """,
                query_params,
            )
            total = (await cursor.fetchone())[0]
            cursor = await db.execute(
                f"""
                SELECT request_id, MIN(timestamp) AS first_timestamp,
                       MAX(timestamp) AS last_timestamp, COUNT(*) AS attempts,
                       SUM(duration_ms) AS total_duration_ms,
                       MAX(api_key_id) AS api_key_id
                FROM fallback_events {index_hint}
                {where_clause}
                GROUP BY request_id
                {having_clause}
                ORDER BY last_timestamp DESC
                LIMIT ? OFFSET ?
                """,
                query_params + [limit, offset],
            )
            page = [dict(row) async for row in cursor]
            if not page:
                return [], total
            ids = [row["request_id"] for row in page]
            cursor = await db.execute(
                f"""
                SELECT request_id, attempt_number, gateway_model, operation,
                       error_type, error_message
                FROM fallback_events
                WHERE request_id IN ({",".join("?" * len(ids))})
                ORDER BY request_id, attempt_number, id
                """,
                ids,
            )
            last_by_request: dict[str, dict] = {}
            async for row in cursor:
                last_by_request[row["request_id"]] = dict(row)
        for row in page:
            last = last_by_request[row["request_id"]]
            row["gateway_model"] = last["gateway_model"]
            row["operation"] = last["operation"]
            row["last_error_type"] = last["error_type"]
            row["last_error_message"] = last["error_message"]
        return page, total

    async def get_fallback_records(
        self,
        limit: int = 25,
        offset: int = 0,
        *,
        api_key_id: int | None = None,
        api_key_unattributed: bool = False,
        operation: str | None = None,
        gateway_model: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        error_type: str | None = None,
    ):
        limit, offset = validate_fallback_records_pagination(limit, offset)
        where_clause, params = _build_fallback_where(
            api_key_id=api_key_id,
            api_key_unattributed=api_key_unattributed,
            operation=operation,
        )
        having_parts = ["COUNT(*) > 1"]
        having_params: list = []
        provider_term = provider.strip() if provider else ""
        if provider_term:
            having_parts.append(
                "MAX(CASE WHEN LOWER(COALESCE(provider, '')) LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END) = 1"
            )
            having_params.append(_like_pattern(provider_term))
        model_term = model.strip() if model else ""
        if model_term:
            pattern = _like_pattern(model_term)
            having_parts.append(
                "MAX(CASE WHEN LOWER(COALESCE(model, '')) LIKE ? ESCAPE '\\' "
                "OR LOWER(COALESCE(gateway_model, '')) LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END) = 1"
            )
            having_params.extend([pattern, pattern])
        if gateway_model:
            having_parts.append("MAX(CASE WHEN gateway_model = ? THEN 1 ELSE 0 END) = 1")
            having_params.append(gateway_model)
        if error_type:
            having_parts.append("MAX(CASE WHEN error_type = ? THEN 1 ELSE 0 END) = 1")
            having_params.append(error_type)
        request_filter = where_clause or ""
        having_clause = "HAVING " + " AND ".join(having_parts)
        query_params = params + having_params
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row

                # A switch is two or more attempts of one operation.
                # One request can carry several operations, so page those pairs.
                cursor = await db.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT request_id, COALESCE(operation, 'chat') as operation
                    FROM fallback_events
                    {request_filter}
                    GROUP BY request_id, COALESCE(operation, 'chat')
                    {having_clause}
                )
                """, query_params)
                row = await cursor.fetchone()
                total_count = row[0]

                cursor = await db.execute(f"""
                SELECT
                    request_id,
                    COALESCE(operation, 'chat') as operation,
                    MAX(timestamp) as latest_ts
                FROM fallback_events
                {request_filter}
                GROUP BY request_id, COALESCE(operation, 'chat')
                {having_clause}
                ORDER BY latest_ts DESC
                LIMIT ? OFFSET ?
                """, query_params + [limit, offset])
                page_pairs = [(row["request_id"], row["operation"]) async for row in cursor]

                if not page_pairs:
                    return [], total_count

                request_ids = list(dict.fromkeys(pair[0] for pair in page_pairs))
                placeholders = ",".join("?" * len(request_ids))
                request_where = ["request_id IN (" + placeholders + ")"]
                request_params = list(request_ids)
                if api_key_unattributed:
                    request_where.append("api_key_id IS NULL")
                elif api_key_id is not None:
                    request_where.append("api_key_id = ?")
                    request_params.append(api_key_id)
                cursor = await db.execute(f"""
                SELECT
                    request_id, timestamp, gateway_model, attempt_number,
                    provider, model, success, error_type, error_message, duration_ms,
                    operation, api_key_id, upstream_key_fingerprint, x_title, cost_usd
                FROM fallback_events
                WHERE {" AND ".join(request_where)}
                ORDER BY request_id, attempt_number
                """, request_params)

                rows = await cursor.fetchall()

                chains: dict[tuple[str, str], list[dict]] = {}
                for row in rows:
                    record = dict(row)
                    operation_name = record["operation"] if record["operation"] is not None else "chat"
                    chains.setdefault((record["request_id"], operation_name), []).append(record)

                records = []
                for rid, operation_name in page_pairs:
                    attempts = chains.get((rid, operation_name), [])
                    if not attempts:
                        continue

                    first = attempts[0]
                    last = attempts[-1]
                    total_duration_ms = sum(a["duration_ms"] for a in attempts)
                    any_success = any(a["success"] for a in attempts)
                    x_title = next((a["x_title"] for a in attempts if a.get("x_title")), None)

                    records.append({
                        "request_id": rid,
                        "timestamp": first["timestamp"],
                        "gateway_model": first["gateway_model"],
                        "x_title": x_title,
                        "total_attempts": len(attempts),
                        "total_duration_ms": total_duration_ms,
                        "success": any_success,
                        "final_provider": last["provider"],
                        "final_model": last["model"],
                        "operation": operation_name,
                        "upstream_key_fingerprint": last["upstream_key_fingerprint"],
                        "attempts": [
                            {
                                "attempt_number": a["attempt_number"],
                                "provider": a["provider"],
                                "model": a["model"],
                                "success": bool(a["success"]),
                                "error_type": a["error_type"],
                                "error_message": a["error_message"],
                                "duration_ms": a["duration_ms"],
                                "cost_usd": a["cost_usd"],
                                "operation": a["operation"],
                                "upstream_key_fingerprint": a["upstream_key_fingerprint"],
                            }
                            for a in attempts
                        ],
                    })

                return records, total_count
        except Exception as e:
            logger.error("Error retrieving fallback records: %s", e)
            return [], 0

    async def get_upstream_stats(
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

                where_parts = ["provider IS NOT NULL", "model IS NOT NULL"]
                params: list = []
                if start_date:
                    where_parts.append("timestamp >= ?")
                    params.append(start_date.isoformat())
                if end_date:
                    where_parts.append("timestamp <= ?")
                    params.append(end_date.isoformat())
                if api_key_id is not None:
                    where_parts.append("api_key_id = ?")
                    params.append(api_key_id)
                where_clause = "WHERE " + " AND ".join(where_parts)

                query = f"""
                SELECT
                    strftime('{date_format}', timestamp) as time_period,
                    COALESCE(operation, 'chat') as operation,
                    gateway_model,
                    provider,
                    model,
                    COALESCE(upstream_key_fingerprint, 'unknown') as upstream_key_fingerprint,
                    COUNT(*) as attempts,
                    SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) as successes,
                    SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) as errors,
                    ROUND(100.0 * SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) as success_rate,
                    CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms,
                    MAX(duration_ms) as max_duration_ms
                FROM fallback_events
                {where_clause}
                GROUP BY time_period, operation, gateway_model, provider, model, upstream_key_fingerprint
                ORDER BY time_period DESC, attempts DESC
                """
                cursor = await db.execute(query, params)
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]
        except ValueError:
            raise
        except Exception as e:
            logger.error("Error retrieving upstream stats: %s", e)
            return []

    async def get_dashboard_fallback(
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
    ) -> dict:
        date_format = _period_date_format(period)
        where_clause, params = _build_fallback_where(
            start_date=start_date,
            end_date=end_date,
            api_key_id=api_key_id,
            api_key_unattributed=api_key_unattributed,
            operation=operation,
            gateway_model=gateway_model,
            provider=provider,
            model=model,
            upstream_key_fingerprint=upstream_key_fingerprint,
        )
        failed_where_clause, failed_params = _build_fallback_where(
            start_date=start_date,
            end_date=end_date,
            api_key_id=api_key_id,
            api_key_unattributed=api_key_unattributed,
            operation=operation,
            gateway_model=gateway_model,
            provider=provider,
            model=model,
            upstream_key_fingerprint=upstream_key_fingerprint,
            success=False,
        )
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row

                cursor = await db.execute(
                    f"""
                    SELECT
                        COUNT(*) as attempts,
                        COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) as successes,
                        COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) as errors,
                        SUM(cost_usd) FILTER (WHERE success = 0) AS failed_cost_usd,
                        COUNT(cost_usd) FILTER (WHERE success = 0) AS priced_errors,
                        CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms,
                        MAX(duration_ms) as max_duration_ms
                    FROM fallback_events
                    {where_clause}
                    """,
                    params,
                )
                row = await cursor.fetchone()
                attempts = int(row["attempts"] or 0) if row else 0
                successes = int(row["successes"] or 0) if row else 0
                errors = int(row["errors"] or 0) if row else 0
                failed_cost = {"usd": row["failed_cost_usd"], "known": row["priced_errors"], "total": errors}
                summary = {
                    "attempts": attempts,
                    "successes": successes,
                    "errors": errors,
                    "success_rate": round(100.0 * successes / attempts, 2) if attempts else 0.0,
                    "avg_duration_ms": row["avg_duration_ms"] if row else None,
                    "max_duration_ms": row["max_duration_ms"] if row else None,
                }

                cursor = await db.execute(
                    f"""
                    SELECT
                        strftime('{date_format}', timestamp) as time_period,
                        COUNT(*) as attempts,
                        COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) as successes,
                        COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) as errors
                    FROM fallback_events
                    {where_clause}
                    GROUP BY time_period
                    ORDER BY time_period ASC
                    """,
                    params,
                )
                series = [dict(row) for row in await cursor.fetchall()]

                cursor = await db.execute(
                    f"""
                    SELECT
                        COALESCE(error_type, 'unknown') as label,
                        COUNT(*) as errors,
                        CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms
                    FROM fallback_events
                    {failed_where_clause}
                    GROUP BY label
                    ORDER BY errors DESC, label ASC
                    LIMIT 20
                    """,
                    failed_params,
                )
                error_types = [dict(row) for row in await cursor.fetchall()]

                # A request is "rescued" when at least one attempt failed but a
                # later one succeeded, and "failed" when no attempt succeeded.
                cursor = await db.execute(
                    f"""
                    SELECT
                        COUNT(*) as total,
                        COALESCE(SUM(CASE WHEN has_error = 1 AND has_success = 1 THEN 1 ELSE 0 END), 0) as rescued,
                        COALESCE(SUM(CASE WHEN has_success = 0 THEN 1 ELSE 0 END), 0) as failed
                    FROM (
                        SELECT
                            request_id,
                            COALESCE(operation, 'chat') as operation,
                            MAX(CASE WHEN success = 0 THEN 1 ELSE 0 END) as has_error,
                            MAX(CASE WHEN success = 1 THEN 1 ELSE 0 END) as has_success
                        FROM fallback_events
                        {where_clause}
                        GROUP BY request_id, COALESCE(operation, 'chat')
                    )
                    """,
                    params,
                )
                row = await cursor.fetchone()
                requests = {
                    "total": int(row["total"] or 0) if row else 0,
                    "rescued": int(row["rescued"] or 0) if row else 0,
                    "failed": int(row["failed"] or 0) if row else 0,
                }

                cursor = await db.execute(
                    f"""
                    SELECT
                        provider,
                        model,
                        COALESCE(operation, 'chat') as operation,
                        COALESCE(upstream_key_fingerprint, 'unknown') as upstream_key_fingerprint,
                        COALESCE(error_type, 'unknown') as error_type,
                        COUNT(*) as errors
                    FROM fallback_events
                    {failed_where_clause}
                    GROUP BY provider, model, COALESCE(operation, 'chat'), upstream_key_fingerprint, error_type
                    ORDER BY errors DESC, error_type ASC
                    """,
                    failed_params,
                )
                top_error_types: dict[tuple[str, str, str, str], str] = {}
                for error_row in await cursor.fetchall():
                    ref = (
                        error_row["provider"],
                        error_row["model"],
                        error_row["operation"],
                        error_row["upstream_key_fingerprint"],
                    )
                    top_error_types.setdefault(ref, error_row["error_type"])

                cursor = await db.execute(
                    f"""
                    SELECT
                        provider || ' / ' || model as label,
                        provider,
                        model,
                        COALESCE(operation, 'chat') as operation,
                        COALESCE(upstream_key_fingerprint, 'unknown') as upstream_key_fingerprint,
                        COUNT(*) as attempts,
                        COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) as successes,
                        COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) as errors,
                        ROUND(100.0 * SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) as success_rate,
                        CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms,
                        MAX(duration_ms) as max_duration_ms
                    FROM fallback_events
                    {where_clause}
                    GROUP BY provider, model, COALESCE(operation, 'chat'), upstream_key_fingerprint
                    ORDER BY attempts DESC
                    LIMIT 20
                    """,
                    params,
                )
                upstream = [dict(row) for row in await cursor.fetchall()]
                for upstream_row in upstream:
                    upstream_row["top_error_type"] = top_error_types.get(
                        (
                            upstream_row["provider"],
                            upstream_row["model"],
                            upstream_row["operation"],
                            upstream_row["upstream_key_fingerprint"],
                        )
                    )

                # Outcome aggregates keyed the same way as the usage breakdowns
                # (provider and "provider / model"), without the top-20 cut, so
                # the dashboard can merge success/error stats into usage rows.
                async def outcome_rows(label_sql: str) -> list[dict]:
                    cursor = await db.execute(
                        f"""
                        SELECT
                            {label_sql} as label,
                            COUNT(*) as attempts,
                            COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) as successes,
                            COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) as errors,
                            ROUND(100.0 * SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) as success_rate
                        FROM fallback_events
                        {where_clause}
                        GROUP BY label
                        """,
                        params,
                    )
                    return [dict(row) for row in await cursor.fetchall()]

                providers = await outcome_rows("COALESCE(provider, 'unknown')")
                targets = await outcome_rows(
                    "COALESCE(provider, 'unknown') || ' / ' || COALESCE(model, 'unknown')"
                )

                # Apply target filters to the failed attempt, after finding its
                # successor. Filtering first would hide a switch to another provider.
                switches = {"requests": 0, "models": []}
                if errors:
                    scope, scope_params = _build_fallback_where(
                        start_date=start_date, end_date=end_date, api_key_id=api_key_id,
                        api_key_unattributed=api_key_unattributed, operation=operation,
                        gateway_model=gateway_model,
                    )
                    cursor = await db.execute(
                        f"""
                        WITH attempts AS (
                            SELECT timestamp, api_key_id, request_id, operation, gateway_model,
                                   provider, model, upstream_key_fingerprint, success,
                                   LEAD(provider) OVER chain AS next_provider,
                                   LEAD(model) OVER chain AS next_model
                            FROM fallback_events
                            {scope}
                            WINDOW chain AS (
                                PARTITION BY api_key_id, request_id, COALESCE(operation, 'chat'), gateway_model
                                ORDER BY attempt_number, id
                            )
                        ), changes AS (
                            SELECT request_id, provider, model FROM attempts
                            {failed_where_clause} AND (provider != next_provider OR model != next_model)
                        )
                        SELECT provider, model, COUNT(*) AS replacements,
                               (SELECT COUNT(DISTINCT request_id) FROM changes) AS switched_requests
                        FROM changes
                        GROUP BY provider, model
                        ORDER BY replacements DESC, provider, model
                        LIMIT 3
                        """,
                        [*scope_params, *failed_params],
                    )
                    for change in await cursor.fetchall():
                        switches["requests"] = change["switched_requests"]
                        switches["models"].append({
                            "provider": change["provider"], "model": change["model"],
                            "replacements": change["replacements"],
                        })
                error_providers = sorted(
                    (item for item in providers if item["errors"]),
                    key=lambda item: (-item["errors"], item["label"]),
                )[:3]

                return {
                    "summary": summary,
                    "requests": requests,
                    "series": series,
                    "error_types": error_types,
                    "upstream": upstream,
                    "providers": providers,
                    "targets": targets,
                    "switches": switches,
                    "failed_cost": failed_cost,
                    "error_providers": [
                        {"label": item["label"], "errors": item["errors"]} for item in error_providers
                    ],
                }
        except ValueError:
            raise
        except Exception as e:
            logger.error("Error retrieving analytics fallback dashboard data: %s", e)
            return {
                "summary": {
                    "attempts": 0,
                    "successes": 0,
                    "errors": 0,
                    "success_rate": 0.0,
                    "avg_duration_ms": None,
                    "max_duration_ms": None,
                },
                "requests": {"total": 0, "rescued": 0, "failed": 0},
                "series": [],
                "error_types": [],
                "upstream": [],
                "providers": [],
                "targets": [],
            }

    async def get_dashboard_fallback_summary(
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
        include_requests: bool = True,
    ) -> dict:
        where_clause, params = _build_fallback_where(
            start_date=start_date,
            end_date=end_date,
            api_key_id=api_key_id,
            api_key_unattributed=api_key_unattributed,
            operation=operation,
            gateway_model=gateway_model,
            provider=provider,
            model=model,
            upstream_key_fingerprint=upstream_key_fingerprint,
        )
        empty_summary = {
            "attempts": 0,
            "successes": 0,
            "errors": 0,
            "success_rate": 0.0,
            "avg_duration_ms": None,
            "max_duration_ms": None,
        }
        try:
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row

                cursor = await db.execute(
                    f"""
                    SELECT
                        COUNT(*) as attempts,
                        COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) as successes,
                        COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) as errors,
                        CAST(AVG(duration_ms) AS INTEGER) as avg_duration_ms,
                        MAX(duration_ms) as max_duration_ms
                    FROM fallback_events
                    {where_clause}
                    """,
                    params,
                )
                row = await cursor.fetchone()
                attempts = int(row["attempts"] or 0) if row else 0
                successes = int(row["successes"] or 0) if row else 0
                errors = int(row["errors"] or 0) if row else 0
                summary = {
                    "attempts": attempts,
                    "successes": successes,
                    "errors": errors,
                    "success_rate": round(100.0 * successes / attempts, 2) if attempts else 0.0,
                    "avg_duration_ms": row["avg_duration_ms"] if row else None,
                    "max_duration_ms": row["max_duration_ms"] if row else None,
                }
                result: dict = {"summary": summary}

                if include_requests:
                    cursor = await db.execute(
                        f"""
                        SELECT
                            COUNT(*) as total,
                            COALESCE(SUM(CASE WHEN has_error = 1 AND has_success = 1 THEN 1 ELSE 0 END), 0) as rescued,
                            COALESCE(SUM(CASE WHEN has_success = 0 THEN 1 ELSE 0 END), 0) as failed
                        FROM (
                            SELECT
                                request_id,
                                COALESCE(operation, 'chat') as operation,
                                MAX(CASE WHEN success = 0 THEN 1 ELSE 0 END) as has_error,
                                MAX(CASE WHEN success = 1 THEN 1 ELSE 0 END) as has_success
                            FROM fallback_events
                            {where_clause}
                            GROUP BY request_id, COALESCE(operation, 'chat')
                        )
                        """,
                        params,
                    )
                    row = await cursor.fetchone()
                    result["requests"] = {
                        "total": int(row["total"] or 0) if row else 0,
                        "rescued": int(row["rescued"] or 0) if row else 0,
                        "failed": int(row["failed"] or 0) if row else 0,
                    }

                return result
        except Exception as e:
            logger.error("Error retrieving analytics fallback summary data: %s", e)
            fallback_empty: dict = {"summary": empty_summary}
            if include_requests:
                fallback_empty["requests"] = {"total": 0, "rescued": 0, "failed": 0}
            return fallback_empty

    async def get_events_count_last_24h(self, api_key_id: int | None = None) -> dict[int, int]:
        """Return a ``{api_key_id: count}`` map for fallback events in the last 24 h.

        When *api_key_id* is given, only that key's count is returned.
        Events with NULL ``api_key_id`` are ignored (no virtual key attribution).
        """
        try:
            cutoff = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
            async with aiosqlite.connect(self.db_path) as db:
                for pragma in RUNTIME_PRAGMAS:
                    await db.execute(pragma)
                db.row_factory = aiosqlite.Row
                if api_key_id is not None:
                    cursor = await db.execute(
                        """
                        SELECT api_key_id, COUNT(*) as cnt
                        FROM fallback_events
                        WHERE timestamp >= ? AND api_key_id = ?
                        GROUP BY api_key_id
                        """,
                        (cutoff, api_key_id),
                    )
                else:
                    cursor = await db.execute(
                        """
                        SELECT api_key_id, COUNT(*) as cnt
                        FROM fallback_events
                        WHERE timestamp >= ? AND api_key_id IS NOT NULL
                        GROUP BY api_key_id
                        """,
                        (cutoff,),
                    )
                rows = await cursor.fetchall()
                return {int(row["api_key_id"]): int(row["cnt"]) for row in rows}
        except Exception as e:
            logger.error("Error retrieving 24h fallback event counts: %s", e)
            return {}

    def cleanup_old_records(self, retention_days: int = 180):
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            apply_runtime_pragmas(conn)
            cursor = conn.cursor()
            cutoff_date = (datetime.now(UTC) - timedelta(days=retention_days)).isoformat()
            deleted_count = 0
            while True:
                cursor.execute(
                    """
                    DELETE FROM fallback_events
                    WHERE id IN (
                        SELECT id FROM fallback_events
                        WHERE timestamp < ?
                        LIMIT ?
                    )
                    """,
                    (cutoff_date, _CLEANUP_BATCH_SIZE),
                )
                batch_deleted = cursor.rowcount
                conn.commit()
                if batch_deleted <= 0:
                    break
                deleted_count += batch_deleted
                if batch_deleted < _CLEANUP_BATCH_SIZE:
                    break
            if deleted_count > 0:
                logger.info("Cleaned up %d old fallback event records (older than %d days)", deleted_count, retention_days)
            else:
                logger.debug("No old fallback event records to clean up")
        except Exception as e:
            logger.error("Error cleaning up old fallback event records: %s", e)
            if conn:
                conn.rollback()
        finally:
            if conn:
                conn.close()
