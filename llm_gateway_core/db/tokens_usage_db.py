import logging
import os
import sqlite3
from datetime import datetime, timedelta, UTC

from ..config.paths import resolve_db_dir
from ..services.accounting import (
    ACCOUNTING_AUDIT_MAX_PAGE_SIZE,
    AccountingError,
    AccountingErrorCode,
    AccountingEvent,
    AccountingEventKind,
    AccountingProjectionMark,
    AccountingSourceAuditRow,
    SourceAcceptance,
    SourceStatus,
    StoredAccountingEvent,
)
from . import accounting_schema
from .accounting_source_sql import (
    _INSERT_ACCOUNTING_COMPONENT_SQL,
    _INSERT_ACCOUNTING_LINK_SQL,
    _SELECT_ACCOUNTING_RETENTION_ROOTS_SQL,
    _SELECT_ACCOUNTING_SOURCE_AUDIT_EVENT_IDS_SQL,
    _SELECT_ACCOUNTING_SOURCE_AUDIT_PAGE_SQL,
    _accepted_event_matches,
    _accounting_components_from_rows,
    _accounting_error,
    _accounting_event_from_rows,
    _accounting_links_from_rows,
    _accounting_source_audit_selected_sql,
    _close_accounting_source_connection,
    _get_accounting_outbox_fingerprint,
    _insert_accounting_outbox,
    _insert_accounting_usage,
    _normalize_accounting_datetime,
    _open_accounting_source_connection,
    _raise_accounting_conflict,
    _read_accounting_audit_manifests,
    _read_accounting_projection_mark,
    _read_projection_metadata,
    _read_stored_accounting_event,
    _rollback_accounting_source_connection,
    _source_audit_row_from_db,
    _upsert_usage_aggregates,
    _validate_accounting_event_id,
    _validate_accounting_fingerprint,
)

# _escape_like, _normalize_since_timestamp and validate_usage_records_pagination
# are re-exported: api/v1/stats.py and tests import them from here.
from .usage_analytics import (  # noqa: F401
    UsageAnalyticsMixin,
    _escape_like,
    _normalize_since_timestamp,
    _utc_isoformat,
    validate_usage_records_pagination,
)
from .write_batcher import WriteBatcher, apply_runtime_pragmas

_SQLITE_IN_CHUNK_SIZE = 500
_CLEANUP_BATCH_SIZE = 2000
ACCOUNTING_RETENTION_BATCH_SIZE = 500
logger = logging.getLogger(__name__)

INSERT_USAGE_SQL = """
INSERT INTO tokens_usage
(timestamp, duration_ms, prompt_tokens, completion_tokens, total_tokens,
 reasoning_tokens, cached_tokens, cost, gateway_model, operation, model, provider, request_id, is_estimated, usage_source, cost_saved, api_key_id, upstream_key_fingerprint, x_title)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

INSERT_USAGE_IDEMPOTENCY_SQL = """
INSERT OR IGNORE INTO usage_idempotency_keys
(idempotency_key, created_at)
VALUES (?, ?)
"""


def _validate_rollup_children(
    conn: sqlite3.Connection,
    event: AccountingEvent,
) -> None:
    child_ids = event.child_event_ids
    if not child_ids:
        return
    rows_by_id: dict[str, sqlite3.Row] = {}
    for start in range(0, len(child_ids), _SQLITE_IN_CHUNK_SIZE):
        chunk = child_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
        placeholders = ", ".join("?" for _ in chunk)
        for row in conn.execute(
            f"""
            SELECT event_id, billing_fingerprint, api_key_id, parent_event_id
            FROM accounting_outbox
            WHERE event_id IN ({placeholders})
            """,
            chunk,
        ):
            rows_by_id[row["event_id"]] = row

    for child_event_id, child_fingerprint in zip(
        event.child_event_ids,
        event.child_fingerprints,
        strict=True,
    ):
        row = rows_by_id.get(child_event_id)
        if (
            row is None
            or row["billing_fingerprint"] != child_fingerprint
            or row["api_key_id"] != event.api_key_id
            or row["parent_event_id"] != event.event_id
        ):
            _raise_accounting_conflict()


def _insert_accounting_manifests(
    conn: sqlite3.Connection,
    event: AccountingEvent,
) -> None:
    if event.components:
        conn.executemany(
            _INSERT_ACCOUNTING_COMPONENT_SQL,
            [
                (
                    event.event_id,
                    ordinal,
                    component.component_kind.value,
                    component.provider,
                    component.model,
                    component.operation,
                    component.gateway_model,
                    component.usage.prompt_tokens,
                    component.usage.completion_tokens,
                    component.usage.total_tokens,
                    component.usage.reasoning_tokens,
                    component.usage.cached_tokens,
                    component.usage.cost,
                    component.cost_source.value,
                    component.billing_fingerprint,
                )
                for ordinal, component in enumerate(event.components)
            ],
        )
    if event.kind is not AccountingEventKind.ROLLUP:
        return
    _validate_rollup_children(conn, event)
    if event.child_event_ids:
        conn.executemany(
            _INSERT_ACCOUNTING_LINK_SQL,
            [
                (event.event_id, ordinal, child_event_id, child_fingerprint)
                for ordinal, (child_event_id, child_fingerprint) in enumerate(
                    zip(event.child_event_ids, event.child_fingerprints, strict=True)
                )
            ],
        )


class TokensUsageDB(UsageAnalyticsMixin):
    def __init__(self, db_filename: str = "tokens_usage.db", write_batcher: WriteBatcher | None = None):
        db_dir = resolve_db_dir(__file__)
        db_path = db_dir / db_filename

        os.makedirs(db_dir, exist_ok=True)

        self.db_path = db_path
        self._batcher = write_batcher
        self._init_db()
        accounting_schema.migrate_accounting_source(self.db_path)
        self._init_retained_analytics()

    def _init_retained_analytics(self) -> None:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            apply_runtime_pragmas(conn)
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            exists = cursor.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'usage_retained_timeline'"
            ).fetchone()
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS usage_retained_timeline (
                timestamp TEXT PRIMARY KEY,
                requests INTEGER NOT NULL,
                recovered_requests INTEGER NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                cost REAL NOT NULL,
                cost_saved REAL NOT NULL,
                duration_ms_sum INTEGER NOT NULL,
                duration_count INTEGER NOT NULL
            ) WITHOUT ROWID
            """)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS usage_retained_provider_costs (
                timestamp TEXT NOT NULL,
                provider TEXT NOT NULL,
                cost REAL NOT NULL,
                PRIMARY KEY (timestamp, provider)
            ) WITHOUT ROWID
            """)

            if not exists:
                cursor.execute("""
                    CREATE TEMP TABLE recovered_usage AS
                    SELECT o.event_id, o.occurred_at AS timestamp, o.total_tokens, o.usage_cost_usd
                    FROM accounting_outbox o LEFT JOIN tokens_usage u
                      ON u.accounting_event_id = o.event_id
                    WHERE o.projected_at IS NOT NULL AND u.id IS NULL
                """)
                cursor.execute("""
                    INSERT INTO usage_retained_timeline
                    SELECT timestamp, COUNT(*), COUNT(*), 0, 0, SUM(total_tokens),
                           SUM(usage_cost_usd), 0, 0, 0
                    FROM recovered_usage GROUP BY timestamp
                """)
                cursor.execute("""
                    INSERT INTO usage_retained_provider_costs
                    SELECT timestamp, provider, SUM(cost) FROM (
                        SELECT r.timestamp, COALESCE(c.provider, 'unknown') AS provider, c.cost_usd AS cost
                        FROM recovered_usage r JOIN accounting_event_components c ON c.event_id = r.event_id
                        UNION ALL
                        SELECT r.timestamp, 'unknown', r.usage_cost_usd
                        FROM recovered_usage r WHERE NOT EXISTS (
                            SELECT 1 FROM accounting_event_components c WHERE c.event_id = r.event_id
                        )
                    ) GROUP BY timestamp, provider
                """)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def set_batcher(self, batcher: WriteBatcher) -> None:
        self._batcher = batcher

    # ------------------------------------------------------------------
    # Durable accounting source (sync, correctness-critical)
    # ------------------------------------------------------------------

    def accept_accounting_event(self, event: AccountingEvent) -> SourceAcceptance:
        if not isinstance(event, AccountingEvent):
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)

        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN IMMEDIATE")
            existing_fingerprint = _get_accounting_outbox_fingerprint(conn, event.event_id)
            if existing_fingerprint is not None:
                if existing_fingerprint != event.billing_fingerprint:
                    _raise_accounting_conflict()
                stored_event = _read_stored_accounting_event(conn, event.event_id, event)
                if stored_event is None or not _accepted_event_matches(
                    stored_event,
                    event,
                ):
                    _raise_accounting_conflict()
                conn.rollback()
                return SourceAcceptance(
                    status=SourceStatus.DUPLICATE,
                    stored_event=stored_event,
                )

            created_at = datetime.now(UTC)
            _insert_accounting_usage(conn, event)
            _insert_accounting_outbox(conn, event, created_at)
            _insert_accounting_manifests(conn, event)
            _upsert_usage_aggregates(conn, event)
            stored_event = _read_stored_accounting_event(conn, event.event_id, event)
            if stored_event is None or stored_event.billing_fingerprint != event.billing_fingerprint:
                _raise_accounting_conflict()

            try:
                accounting_schema.commit_accounting_transaction(conn)
            except Exception as commit_error:
                if conn.in_transaction:
                    conn.rollback()
                active_conn = conn
                conn = None
                _close_accounting_source_connection(
                    active_conn,
                    primary_error=commit_error,
                )
                return self._recover_accounting_acceptance(event)
            return SourceAcceptance(
                status=SourceStatus.ACCEPTED,
                stored_event=stored_event,
            )
        except AccountingError as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )

    def _recover_accounting_acceptance(self, event: AccountingEvent) -> SourceAcceptance:
        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN")
            stored_event = _read_stored_accounting_event(conn, event.event_id, event)
            if stored_event is None:
                raise _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if not _accepted_event_matches(stored_event, event):
                _raise_accounting_conflict()
            conn.rollback()
            return SourceAcceptance(
                status=SourceStatus.RECOVERED,
                stored_event=stored_event,
            )
        except AccountingError as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )

    def get_accounting_event(self, event_id: str) -> StoredAccountingEvent | None:
        event_id = _validate_accounting_event_id(event_id)
        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN")
            stored_event = _read_stored_accounting_event(conn, event_id)
            conn.rollback()
            return stored_event
        except AccountingError as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )

    def list_accounting_source_audit_rows(
        self,
        *,
        limit: int,
        after_event_id: str | None = None,
        event_ids: tuple[str, ...] | None = None,
    ) -> tuple[AccountingSourceAuditRow, ...]:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= ACCOUNTING_AUDIT_MAX_PAGE_SIZE
        ):
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
        if after_event_id is not None:
            after_event_id = _validate_accounting_event_id(after_event_id)
        if event_ids is not None:
            if (
                type(event_ids) is not tuple
                or len(event_ids) > ACCOUNTING_AUDIT_MAX_PAGE_SIZE
                or any(not isinstance(event_id, str) for event_id in event_ids)
            ):
                raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
            event_ids = tuple(_validate_accounting_event_id(event_id) for event_id in event_ids)
            if len(set(event_ids)) != len(event_ids):
                raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
            if not event_ids:
                return ()

        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN")
            if event_ids is None:
                rows = conn.execute(
                    _SELECT_ACCOUNTING_SOURCE_AUDIT_PAGE_SQL,
                    {
                        "after_event_id": after_event_id or "",
                        "limit": limit,
                    },
                ).fetchall()
            else:
                rows = conn.execute(
                    _accounting_source_audit_selected_sql(event_ids),
                    {
                        f"event_id_{ordinal}": event_id
                        for ordinal, event_id in enumerate(event_ids)
                    },
                ).fetchall()
            if event_ids is None and len(rows) > limit:
                _raise_accounting_conflict()
            manifests = _read_accounting_audit_manifests(conn, rows)

            audit_rows: list[AccountingSourceAuditRow] = []
            previous_event_id = after_event_id if event_ids is None else None
            for row in rows:
                manifest = manifests.get(row["event_id"], ((), (), ()))
                audit_row = _source_audit_row_from_db(
                    row,
                    components=manifest[0],
                    child_event_ids=manifest[1],
                    child_fingerprints=manifest[2],
                )
                if previous_event_id is not None and audit_row.event_id <= previous_event_id:
                    _raise_accounting_conflict()
                audit_rows.append(audit_row)
                previous_event_id = audit_row.event_id
            conn.rollback()
            return tuple(audit_rows)
        except AccountingError as exc:
            primary_error = exc
            if conn is not None:
                _rollback_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None:
                _rollback_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None:
                _rollback_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )

    def list_accounting_source_audit_event_ids(
        self,
        *,
        limit: int,
        after_event_id: str | None = None,
        since: datetime | None = None,
        before: datetime | None = None,
    ) -> tuple[str, ...]:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= ACCOUNTING_AUDIT_MAX_PAGE_SIZE
        ):
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
        if after_event_id is not None:
            after_event_id = _validate_accounting_event_id(after_event_id)
        if since is not None:
            since = _normalize_accounting_datetime(since)
        if before is not None:
            before = _normalize_accounting_datetime(before)
        if since is not None and before is not None and since >= before:
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)

        outbox_time_clause = ""
        usage_time_clause = ""
        params: dict[str, object] = {
            "after_event_id": after_event_id or "",
            "limit": limit,
        }
        if since is not None and before is not None:
            # Window [since, before): usage rows whose outbox event lies outside
            # the window belong to another window and are skipped here.
            outbox_time_clause = "AND created_at >= :since AND created_at < :before"
            usage_time_clause = """AND usage.timestamp >= :since
                AND usage.timestamp < :before
                AND NOT EXISTS (
                    SELECT 1 FROM accounting_outbox AS current
                    WHERE current.event_id = usage.accounting_event_id
                      AND (current.created_at >= :before OR current.created_at < :since)
                )"""
            params["since"] = _utc_isoformat(since)
            params["before"] = _utc_isoformat(before)
        elif since is not None:
            outbox_time_clause = "AND created_at >= :boundary"
            usage_time_clause = "AND usage.timestamp >= :boundary"
            params["boundary"] = _utc_isoformat(since)
        elif before is not None:
            outbox_time_clause = "AND created_at < :boundary"
            usage_time_clause = """AND usage.timestamp < :boundary
                AND NOT EXISTS (
                    SELECT 1 FROM accounting_outbox AS current
                    WHERE current.event_id = usage.accounting_event_id
                      AND current.created_at >= :boundary
                )"""
            params["boundary"] = _utc_isoformat(before)

        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN")
            rows = conn.execute(
                _SELECT_ACCOUNTING_SOURCE_AUDIT_EVENT_IDS_SQL.format(
                    outbox_time_clause=outbox_time_clause,
                    usage_time_clause=usage_time_clause,
                    outbox_index="INDEXED BY ix_accounting_outbox_created" if since is not None else "",
                    usage_index="INDEXED BY ix_tokens_usage_accounting_time" if since is not None else "",
                ),
                params,
            ).fetchall()
            result = tuple(_validate_accounting_event_id(row["event_id"]) for row in rows)
            conn.rollback()
            return result
        except AccountingError as exc:
            primary_error = exc
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(conn, primary_error=primary_error)

    def list_pending_accounting_events(
        self,
        *,
        limit: int,
        after: tuple[datetime, str] | None = None,
    ) -> tuple[StoredAccountingEvent, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
        after_created_at: str | None = None
        after_event_id: str | None = None
        if after is not None:
            if not isinstance(after, tuple) or len(after) != 2:
                raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
            after_created_at = _normalize_accounting_datetime(after[0]).isoformat()
            after_event_id = _validate_accounting_event_id(after[1])

        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN")
            if after_created_at is None:
                outbox_rows = conn.execute(
                    """
                    SELECT event_id, schema_version, event_kind, billing_fingerprint, api_key_id,
                           usage_cost_usd, total_tokens, cost_source, request_id, parent_event_id,
                           http_method, route_template, occurred_at, created_at, projected_at,
                           projection_attempts, last_attempt_at, last_error_code
                    FROM accounting_outbox
                    WHERE projected_at IS NULL
                    ORDER BY created_at, event_id
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                outbox_rows = conn.execute(
                    """
                    SELECT event_id, schema_version, event_kind, billing_fingerprint, api_key_id,
                           usage_cost_usd, total_tokens, cost_source, request_id, parent_event_id,
                           http_method, route_template, occurred_at, created_at, projected_at,
                           projection_attempts, last_attempt_at, last_error_code
                    FROM accounting_outbox
                    WHERE projected_at IS NULL
                      AND (created_at, event_id) > (?, ?)
                    ORDER BY created_at, event_id
                    LIMIT ?
                    """,
                    (after_created_at, after_event_id, limit),
                ).fetchall()
            if not outbox_rows:
                conn.rollback()
                return ()

            event_ids = [row["event_id"] for row in outbox_rows]
            usage_by_event_id: dict[str, list[sqlite3.Row]] = {eid: [] for eid in event_ids}
            components_by_event_id: dict[str, list[sqlite3.Row]] = {eid: [] for eid in event_ids}
            links_by_event_id: dict[str, list[sqlite3.Row]] = {eid: [] for eid in event_ids}

            for start in range(0, len(event_ids), _SQLITE_IN_CHUNK_SIZE):
                chunk = event_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
                placeholders = ", ".join("?" for _ in chunk)

                for urow in conn.execute(
                    f"""
                    SELECT id, timestamp, duration_ms, ttft_ms, prompt_tokens, completion_tokens,
                           total_tokens, reasoning_tokens, cached_tokens, cost, gateway_model,
                           operation, model, provider, request_id, is_estimated, cost_unavailable,
                           cost_saved, api_key_id, accounting_event_id, accounting_kind,
                           parent_accounting_event_id, native_costs
                    FROM tokens_usage
                    WHERE accounting_event_id IN ({placeholders})
                    """,
                    chunk,
                ):
                    eid = urow["accounting_event_id"]
                    if eid in usage_by_event_id:
                        usage_by_event_id[eid].append(urow)

                for crow in conn.execute(
                    f"""
                    SELECT event_id, ordinal, component_kind, provider, model, operation,
                           gateway_model, prompt_tokens, completion_tokens, total_tokens,
                           reasoning_tokens, cached_tokens, cost_usd, cost_source,
                           component_fingerprint
                    FROM accounting_event_components
                    WHERE event_id IN ({placeholders})
                    ORDER BY event_id COLLATE BINARY, ordinal
                    """,
                    chunk,
                ):
                    eid = crow["event_id"]
                    if eid in components_by_event_id:
                        components_by_event_id[eid].append(crow)

                for lrow in conn.execute(
                    f"""
                    SELECT links.parent_event_id AS event_id, links.ordinal,
                           links.child_event_id, links.child_billing_fingerprint,
                           child.billing_fingerprint AS stored_child_fingerprint,
                           child.api_key_id AS child_api_key_id,
                           child.parent_event_id AS child_parent_event_id
                    FROM accounting_event_links AS links
                    LEFT JOIN accounting_outbox AS child
                      ON child.event_id = links.child_event_id
                    WHERE links.parent_event_id IN ({placeholders})
                    ORDER BY links.parent_event_id COLLATE BINARY, links.ordinal
                    """,
                    chunk,
                ):
                    eid = lrow["event_id"]
                    if eid in links_by_event_id:
                        links_by_event_id[eid].append(lrow)

            pending: list[StoredAccountingEvent] = []
            for outbox in outbox_rows:
                eid = outbox["event_id"]
                usage_rows = usage_by_event_id[eid]
                if len(usage_rows) != 1:
                    _raise_accounting_conflict()
                usage_row = usage_rows[0]
                components = _accounting_components_from_rows(components_by_event_id[eid])
                child_event_ids, child_fingerprints = _accounting_links_from_rows(
                    links_by_event_id[eid],
                    event_id=eid,
                    api_key_id=outbox["api_key_id"],
                )
                event = _accounting_event_from_rows(
                    outbox,
                    usage_row,
                    components=components,
                    child_event_ids=child_event_ids,
                    child_fingerprints=child_fingerprints,
                )
                try:
                    created_at, projected_at, attempts, last_attempt_at, last_error_code = (
                        _read_projection_metadata(outbox)
                    )
                    if projected_at is not None:
                        _raise_accounting_conflict()
                    stored_event = StoredAccountingEvent(
                        event=event,
                        usage_row_id=usage_row["id"],
                        created_at=created_at,
                        projected_at=projected_at,
                        projection_attempts=attempts,
                        last_attempt_at=last_attempt_at,
                        last_error_code=last_error_code,
                    )
                except AccountingError:
                    _raise_accounting_conflict()
                except (TypeError, ValueError):
                    _raise_accounting_conflict()
                pending.append(stored_event)
            conn.rollback()
            return tuple(pending)
        except AccountingError as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )

    def mark_accounting_event_projected(
        self,
        event_id: str,
        fingerprint: str,
        projected_at: datetime,
    ) -> AccountingProjectionMark:
        return self._update_accounting_projection(
            event_id=event_id,
            fingerprint=fingerprint,
            attempted_at=projected_at,
            projected_at=projected_at,
            error_code=None,
        )

    def mark_accounting_projection_failed(
        self,
        event_id: str,
        fingerprint: str,
        reason_code: AccountingErrorCode,
        attempted_at: datetime,
    ) -> AccountingProjectionMark:
        if not isinstance(reason_code, AccountingErrorCode):
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
        return self._update_accounting_projection(
            event_id=event_id,
            fingerprint=fingerprint,
            attempted_at=attempted_at,
            projected_at=None,
            error_code=reason_code,
        )

    def _update_accounting_projection(
        self,
        *,
        event_id: str,
        fingerprint: str,
        attempted_at: datetime,
        projected_at: datetime | None,
        error_code: AccountingErrorCode | None,
    ) -> AccountingProjectionMark:
        event_id = _validate_accounting_event_id(event_id)
        fingerprint = _validate_accounting_fingerprint(fingerprint)
        attempted_at = _normalize_accounting_datetime(attempted_at)
        if projected_at is not None:
            projected_at = _normalize_accounting_datetime(projected_at)

        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN IMMEDIATE")
            current_mark = _read_accounting_projection_mark(conn, event_id)
            if current_mark is None:
                raise _accounting_error(AccountingErrorCode.ORPHAN_SOURCE)
            if current_mark.billing_fingerprint != fingerprint:
                _raise_accounting_conflict()
            if current_mark.projected_at is not None:
                conn.rollback()
                return current_mark

            current = _read_stored_accounting_event(conn, event_id)
            if current is None:
                _raise_accounting_conflict()

            if projected_at is None:
                cursor = conn.execute(
                    """
                    UPDATE accounting_outbox
                    SET projection_attempts = projection_attempts + 1,
                        last_attempt_at = ?, last_error_code = ?
                    WHERE event_id = ? AND billing_fingerprint = ?
                      AND projected_at IS NULL
                    """,
                    (attempted_at.isoformat(), error_code.value, event_id, fingerprint),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE accounting_outbox
                    SET projected_at = ?,
                        projection_attempts = projection_attempts + 1,
                        last_attempt_at = ?, last_error_code = NULL
                    WHERE event_id = ? AND billing_fingerprint = ?
                      AND projected_at IS NULL
                    """,
                    (
                        projected_at.isoformat(),
                        attempted_at.isoformat(),
                        event_id,
                        fingerprint,
                    ),
                )
            if cursor.rowcount != 1:
                _raise_accounting_conflict()
            updated = _read_accounting_projection_mark(conn, event_id)
            if updated is None:
                _raise_accounting_conflict()
            try:
                accounting_schema.commit_accounting_transaction(conn)
            except Exception as commit_error:
                if conn.in_transaction:
                    conn.rollback()
                active_conn = conn
                conn = None
                _close_accounting_source_connection(
                    active_conn,
                    primary_error=commit_error,
                )
                return self._recover_accounting_projection_update(
                    event_id=event_id,
                    fingerprint=fingerprint,
                    attempted_at=attempted_at,
                    projected_at=projected_at,
                    error_code=error_code,
                    expected_projection_attempts=updated.projection_attempts,
                )
            return updated
        except AccountingError as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )

    def _recover_accounting_projection_update(
        self,
        *,
        event_id: str,
        fingerprint: str,
        attempted_at: datetime,
        projected_at: datetime | None,
        error_code: AccountingErrorCode | None,
        expected_projection_attempts: int,
    ) -> AccountingProjectionMark:
        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN")
            current = _read_accounting_projection_mark(conn, event_id)
            if current is None:
                raise _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if current.billing_fingerprint != fingerprint:
                _raise_accounting_conflict()
            if projected_at is None:
                recovered = (
                    error_code is not None
                    and current.projection_attempts == expected_projection_attempts
                    and current.projected_at is None
                    and current.last_attempt_at == attempted_at
                    and current.last_error_code is error_code
                )
            else:
                recovered = (
                    current.projection_attempts == expected_projection_attempts
                    and current.projected_at == projected_at
                    and current.last_attempt_at == attempted_at
                    and current.last_error_code is None
                )
            if not recovered:
                raise _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            conn.rollback()
            return current
        except AccountingError as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None and conn.in_transaction:
                conn.rollback()
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(
                    conn,
                    primary_error=primary_error,
                )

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
            CREATE TABLE IF NOT EXISTS tokens_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                duration_ms INTEGER,
                ttft_ms INTEGER,
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                total_tokens INTEGER DEFAULT 0,
                reasoning_tokens INTEGER DEFAULT 0,
                cached_tokens INTEGER DEFAULT 0,
                cost REAL DEFAULT 0.0,
                gateway_model TEXT,
                operation TEXT,
                model TEXT,
                provider TEXT,
                request_id TEXT,
                is_estimated INTEGER NOT NULL DEFAULT 0,
                usage_source TEXT,
                cost_saved REAL NOT NULL DEFAULT 0.0,
                api_key_id INTEGER,
                upstream_key_fingerprint TEXT,
                x_title TEXT,
                cost_unavailable INTEGER NOT NULL DEFAULT 0,
                client_ip TEXT,
                client_user_agent TEXT,
                fallback_depth INTEGER,
                native_costs TEXT
            )
            ''')

            cursor.execute("PRAGMA table_info(tokens_usage)")
            existing_columns = {row[1] for row in cursor.fetchall()}
            if "native_costs" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN native_costs TEXT")
            if "request_id" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN request_id TEXT")
            if "gateway_model" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN gateway_model TEXT")
            if "operation" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN operation TEXT")
            if "duration_ms" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN duration_ms INTEGER")
            if "ttft_ms" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN ttft_ms INTEGER")
            if "reasoning_tokens" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN reasoning_tokens INTEGER DEFAULT 0")
            if "is_estimated" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN is_estimated INTEGER NOT NULL DEFAULT 0")
            if "usage_source" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN usage_source TEXT")
            if "cost_saved" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN cost_saved REAL NOT NULL DEFAULT 0.0")
            if "api_key_id" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN api_key_id INTEGER")
            if "upstream_key_fingerprint" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN upstream_key_fingerprint TEXT")
            if "x_title" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN x_title TEXT")
            if "cost_unavailable" not in existing_columns:
                cursor.execute(
                    "ALTER TABLE tokens_usage ADD COLUMN cost_unavailable INTEGER NOT NULL DEFAULT 0"
                )
            if "client_ip" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN client_ip TEXT")
            if "client_user_agent" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN client_user_agent TEXT")
            if "fallback_depth" not in existing_columns:
                cursor.execute("ALTER TABLE tokens_usage ADD COLUMN fallback_depth INTEGER")

            cursor.execute("DROP INDEX IF EXISTS idx_tokens_usage_timestamp")

            # Composite index — ``get_aggregated_usage`` groups by time bucket
            # *and* gateway_model; a composite index lets SQLite satisfy both
            # the timestamp range filter and the grouping prefix in one seek.
            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_tokens_usage_timestamp_gateway_model
            ON tokens_usage (timestamp, gateway_model)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_tokens_usage_api_key_timestamp
            ON tokens_usage (api_key_id, timestamp DESC)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_tokens_usage_api_key_operation_timestamp
            ON tokens_usage (api_key_id, operation, timestamp DESC)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_tokens_usage_provider_model_timestamp
            ON tokens_usage (provider, model, timestamp DESC)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_tokens_usage_upstream_key_timestamp
            ON tokens_usage (upstream_key_fingerprint, timestamp DESC)
            ''')

            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_tokens_usage_x_title_timestamp
            ON tokens_usage (x_title, timestamp DESC)
            ''')

            cursor.execute('''
            CREATE TABLE IF NOT EXISTS usage_idempotency_keys (
                idempotency_key TEXT PRIMARY KEY,
                created_at DATETIME NOT NULL
            )
            ''')

            # Durable analytics aggregates: raw tokens_usage rows are pruned by
            # cleanup_old_records(), so long-horizon totals/series must live in
            # tables the retention loop never touches. Both are updated in the
            # same transaction as the raw usage insert (accept_accounting_event).
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS usage_hourly (
                hour TEXT PRIMARY KEY,
                requests INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                cost REAL NOT NULL DEFAULT 0.0,
                cost_saved REAL NOT NULL DEFAULT 0.0,
                duration_ms_sum INTEGER NOT NULL DEFAULT 0,
                duration_count INTEGER NOT NULL DEFAULT 0
            )
            ''')

            cursor.execute('''
            CREATE TABLE IF NOT EXISTS usage_lifetime (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                requests INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                cost REAL NOT NULL DEFAULT 0.0,
                cost_saved REAL NOT NULL DEFAULT 0.0,
                first_event_at TEXT
            )
            ''')

            # One-time backfill: seed the durable aggregates from raw rows that
            # existed before this schema was introduced, so unfiltered series
            # can read exclusively from usage_hourly (hourly ⊇ raw afterwards).
            hourly_rows = cursor.execute("SELECT COUNT(*) FROM usage_hourly").fetchone()[0]
            if hourly_rows == 0:
                cursor.execute('''
                INSERT INTO usage_hourly (
                    hour, requests, prompt_tokens, completion_tokens, total_tokens,
                    cost, cost_saved, duration_ms_sum, duration_count
                )
                SELECT
                    strftime('%Y-%m-%dT%H:00:00', timestamp),
                    COUNT(*),
                    COALESCE(SUM(prompt_tokens), 0),
                    COALESCE(SUM(completion_tokens), 0),
                    COALESCE(SUM(total_tokens), 0),
                    COALESCE(SUM(cost), 0.0),
                    COALESCE(SUM(cost_saved), 0.0),
                    COALESCE(SUM(COALESCE(duration_ms, 0)), 0),
                    COUNT(duration_ms)
                FROM tokens_usage
                WHERE strftime('%Y-%m-%dT%H:00:00', timestamp) IS NOT NULL
                GROUP BY 1
                ''')
            lifetime_rows = cursor.execute("SELECT COUNT(*) FROM usage_lifetime").fetchone()[0]
            if lifetime_rows == 0:
                cursor.execute('''
                INSERT INTO usage_lifetime (
                    id, requests, prompt_tokens, completion_tokens, total_tokens,
                    cost, cost_saved, first_event_at
                )
                SELECT
                    1,
                    COUNT(*),
                    COALESCE(SUM(prompt_tokens), 0),
                    COALESCE(SUM(completion_tokens), 0),
                    COALESCE(SUM(total_tokens), 0),
                    COALESCE(SUM(cost), 0.0),
                    COALESCE(SUM(cost_saved), 0.0),
                    MIN(timestamp)
                FROM tokens_usage
                HAVING COUNT(*) > 0
                ''')

            conn.commit()
            logger.info("Tokens usage database initialized at %s", self.db_path)
        except Exception as e:
            logger.error("Error initializing tokens usage database: %s", e)
            if conn:
                conn.rollback()
            raise
        finally:
            if conn:
                conn.close()

    # ------------------------------------------------------------------
    # Writes — fire-and-forget via WriteBatcher (thread-safe, sync)
    # ------------------------------------------------------------------

    def insert_usage(self, tokens_usage: dict) -> None:
        """Enqueue a usage record for batched writing.

        This method is **synchronous and thread-safe** so it can be called
        from the chat-logging background thread as well as from coroutines.
        """
        timestamp = datetime.now(UTC).isoformat()
        params = (
            timestamp,
            tokens_usage.get("duration_ms"),
            tokens_usage.get("prompt_tokens", 0),
            tokens_usage.get("completion_tokens", 0),
            tokens_usage.get("total_tokens", 0),
            tokens_usage.get("reasoning_tokens", 0),
            tokens_usage.get("cached_tokens", 0),
            tokens_usage.get("cost", 0.0),
            tokens_usage.get("gateway_model"),
            tokens_usage.get("operation"),
            tokens_usage.get("model"),
            tokens_usage.get("provider"),
            tokens_usage.get("request_id"),
            1 if tokens_usage.get("is_estimated") else 0,
            tokens_usage.get("usage_source"),
            float(tokens_usage.get("cost_saved") or 0.0),
            tokens_usage.get("api_key_id"),
            tokens_usage.get("upstream_key_fingerprint"),
            tokens_usage.get("x_title"),
        )
        if self._batcher is not None:
            self._batcher.enqueue(INSERT_USAGE_SQL, params)
        else:
            # Fallback for tests / standalone usage without batcher.
            self._insert_sync(params)

    def insert_usage_once(self, idempotency_key: str, tokens_usage: dict) -> bool:
        """Persist a usage row once for a durable idempotency key.

        This bypasses WriteBatcher because the idempotency key and the usage
        row must commit atomically.
        """
        if not idempotency_key:
            raise ValueError("idempotency_key must not be empty")

        timestamp = datetime.now(UTC).isoformat()
        params = (
            timestamp,
            tokens_usage.get("duration_ms"),
            tokens_usage.get("prompt_tokens", 0),
            tokens_usage.get("completion_tokens", 0),
            tokens_usage.get("total_tokens", 0),
            tokens_usage.get("reasoning_tokens", 0),
            tokens_usage.get("cached_tokens", 0),
            tokens_usage.get("cost", 0.0),
            tokens_usage.get("gateway_model"),
            tokens_usage.get("operation"),
            tokens_usage.get("model"),
            tokens_usage.get("provider"),
            tokens_usage.get("request_id"),
            1 if tokens_usage.get("is_estimated") else 0,
            tokens_usage.get("usage_source"),
            float(tokens_usage.get("cost_saved") or 0.0),
            tokens_usage.get("api_key_id"),
            tokens_usage.get("upstream_key_fingerprint"),
            tokens_usage.get("x_title"),
        )
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            apply_runtime_pragmas(conn)
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(INSERT_USAGE_IDEMPOTENCY_SQL, (idempotency_key, timestamp))
            if cursor.rowcount == 0:
                conn.rollback()
                return False
            conn.execute(INSERT_USAGE_SQL, params)
            conn.commit()
            return True
        except Exception as e:
            logger.error("Error inserting idempotent token usage data: %s", e)
            if conn:
                conn.rollback()
            raise
        finally:
            if conn:
                conn.close()

    def _insert_sync(self, params: tuple) -> None:
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            # journal_mode=WAL was set persistently in _init_db; only apply the
            # per-connection pragmas here.
            apply_runtime_pragmas(conn)
            conn.execute(INSERT_USAGE_SQL, params)
            conn.commit()
        except Exception as e:
            logger.error("Error inserting token usage data: %s", e)
            if conn:
                conn.rollback()
        finally:
            if conn:
                conn.close()

    def cleanup_old_records(self, retention_days: int = 180):
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            apply_runtime_pragmas(conn)
            cursor = conn.cursor()
            cutoff_date = (datetime.now(UTC) - timedelta(days=retention_days)).isoformat()
            deleted_count = 0
            while True:
                cursor.execute("BEGIN IMMEDIATE")
                cursor.execute("CREATE TEMP TABLE IF NOT EXISTS cleanup_usage_ids (id INTEGER PRIMARY KEY)")
                cursor.execute("DELETE FROM cleanup_usage_ids")
                cursor.execute(
                    """
                    INSERT INTO cleanup_usage_ids
                    SELECT id FROM tokens_usage
                    WHERE timestamp < ?
                      AND (accounting_event_id IS NULL OR EXISTS (
                          SELECT 1 FROM accounting_outbox
                          WHERE event_id = tokens_usage.accounting_event_id
                            AND projected_at IS NOT NULL
                      ))
                    LIMIT ?
                    """, (cutoff_date, _CLEANUP_BATCH_SIZE),
                )
                cursor.execute("""
                    INSERT INTO usage_retained_timeline
                    SELECT u.timestamp, COUNT(*), 0, COALESCE(SUM(u.prompt_tokens), 0),
                           COALESCE(SUM(u.completion_tokens), 0), COALESCE(SUM(u.total_tokens), 0),
                           COALESCE(SUM(u.cost), 0), COALESCE(SUM(u.cost_saved), 0),
                           COALESCE(SUM(u.duration_ms), 0), COUNT(u.duration_ms)
                    FROM tokens_usage u WHERE u.id IN (SELECT id FROM cleanup_usage_ids)
                    GROUP BY u.timestamp
                    ON CONFLICT(timestamp) DO UPDATE SET
                        requests = requests + excluded.requests,
                        prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                        completion_tokens = completion_tokens + excluded.completion_tokens,
                        total_tokens = total_tokens + excluded.total_tokens,
                        cost = cost + excluded.cost,
                        cost_saved = cost_saved + excluded.cost_saved,
                        duration_ms_sum = duration_ms_sum + excluded.duration_ms_sum,
                        duration_count = duration_count + excluded.duration_count
                """)
                cursor.execute("""
                    INSERT INTO usage_retained_provider_costs
                    SELECT timestamp, provider, SUM(cost) FROM (
                        SELECT u.timestamp, COALESCE(c.provider, 'unknown') AS provider, c.cost_usd AS cost
                        FROM tokens_usage u JOIN accounting_event_components c ON c.event_id = u.accounting_event_id
                        WHERE u.id IN (SELECT id FROM cleanup_usage_ids)
                        UNION ALL
                        SELECT u.timestamp, COALESCE(u.provider, 'unknown'), COALESCE(u.cost, 0)
                        FROM tokens_usage u
                        WHERE u.id IN (SELECT id FROM cleanup_usage_ids) AND NOT EXISTS (SELECT 1 FROM accounting_event_components c
                                          WHERE c.event_id = u.accounting_event_id)
                    ) GROUP BY timestamp, provider
                    ON CONFLICT(timestamp, provider) DO UPDATE SET cost = cost + excluded.cost
                """)
                cursor.execute("DELETE FROM tokens_usage WHERE id IN (SELECT id FROM cleanup_usage_ids)")
                batch_deleted = cursor.rowcount
                conn.commit()
                if batch_deleted <= 0:
                    break
                deleted_count += batch_deleted
                if batch_deleted < _CLEANUP_BATCH_SIZE:
                    break
            if deleted_count > 0:
                logger.info("Cleaned up %d old token usage records (older than %d days)", deleted_count, retention_days)
            else:
                logger.debug("No old token usage records to clean up")
        except Exception as e:
            logger.error("Error cleaning up old token usage records: %s", e)
            if conn:
                conn.rollback()
        finally:
            if conn:
                conn.close()

    def cleanup_accounting_records(
        self,
        *,
        cutoff: datetime,
        batch_size: int = ACCOUNTING_RETENTION_BATCH_SIZE,
        max_batches: int | None = None,
    ) -> int:
        """Delete projected accounting families older than ``cutoff``.

        Each batch is its own transaction. Pending events and events still
        referenced by ``tokens_usage`` rows are never deleted. Returns the number
        of deleted outbox rows.
        """
        cutoff = _normalize_accounting_datetime(cutoff)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
        if max_batches is not None and (
            isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches <= 0
        ):
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)

        deleted_total = 0
        batches = 0
        while max_batches is None or batches < max_batches:
            deleted, roots = self._cleanup_accounting_batch(cutoff=cutoff, batch_size=batch_size)
            deleted_total += deleted
            batches += 1
            if roots < batch_size:
                break
        return deleted_total

    def _cleanup_accounting_batch(self, *, cutoff: datetime, batch_size: int) -> tuple[int, int]:
        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN IMMEDIATE")
            root_ids = tuple(
                row["event_id"]
                for row in conn.execute(
                    _SELECT_ACCOUNTING_RETENTION_ROOTS_SQL,
                    {"cutoff": cutoff.isoformat(), "batch": batch_size},
                )
            )
            if not root_ids:
                conn.rollback()
                return 0, 0
            child_ids: list[str] = []
            for start in range(0, len(root_ids), _SQLITE_IN_CHUNK_SIZE):
                chunk = root_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
                placeholders = ", ".join("?" for _ in chunk)
                child_ids.extend(
                    row["child_event_id"]
                    for row in conn.execute(
                        f"""
                        SELECT child_event_id FROM accounting_event_links
                        WHERE parent_event_id IN ({placeholders})
                        """,
                        chunk,
                    )
                )
            event_ids = tuple(dict.fromkeys((*root_ids, *child_ids)))
            deleted = 0
            # FK order: links -> components -> outbox. A link that still points at
            # a deleted child from outside the batch fails with FK RESTRICT.
            for table, column in (
                ("accounting_event_links", "parent_event_id"),
                ("accounting_event_components", "event_id"),
                ("accounting_outbox", "event_id"),
            ):
                for start in range(0, len(event_ids), _SQLITE_IN_CHUNK_SIZE):
                    chunk = event_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
                    placeholders = ", ".join("?" for _ in chunk)
                    cursor = conn.execute(
                        f"DELETE FROM {table} WHERE {column} IN ({placeholders})",
                        chunk,
                    )
                    if table == "accounting_outbox":
                        deleted += cursor.rowcount
            accounting_schema.commit_accounting_transaction(conn)
            return deleted, len(root_ids)
        except AccountingError as exc:
            primary_error = exc
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(conn, primary_error=primary_error)

    def existing_accounting_event_ids(self, event_ids: tuple[str, ...]) -> frozenset[str]:
        """Return the subset of ``event_ids`` that still have an outbox row."""
        if type(event_ids) is not tuple:
            raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
        event_ids = tuple(_validate_accounting_event_id(event_id) for event_id in event_ids)
        if not event_ids:
            return frozenset()
        conn: sqlite3.Connection | None = None
        primary_error: BaseException | None = None
        try:
            conn = _open_accounting_source_connection(self.db_path)
            conn.execute("BEGIN")
            existing: set[str] = set()
            for start in range(0, len(event_ids), _SQLITE_IN_CHUNK_SIZE):
                chunk = event_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
                placeholders = ", ".join("?" for _ in chunk)
                existing.update(
                    row["event_id"]
                    for row in conn.execute(
                        f"SELECT event_id FROM accounting_outbox WHERE event_id IN ({placeholders})",
                        chunk,
                    )
                )
            conn.rollback()
            return frozenset(existing)
        except AccountingError as exc:
            primary_error = exc
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise
        except Exception:
            primary_error = _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED)
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise primary_error from None
        except BaseException as exc:
            primary_error = exc
            if conn is not None:
                _rollback_accounting_source_connection(conn, primary_error=primary_error)
            raise
        finally:
            if conn is not None:
                _close_accounting_source_connection(conn, primary_error=primary_error)
