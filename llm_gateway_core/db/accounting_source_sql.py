import json
import re
import sqlite3
from dataclasses import replace
from datetime import datetime, UTC

from ..services.accounting import (
    AccountingError,
    AccountingErrorCode,
    AccountingEvent,
    AccountingEventKind,
    AccountingParentLinkState,
    AccountingProjectionMark,
    AccountingSourceAuditKind,
    AccountingSourceAuditRow,
    AccountingUsage,
    BillingComponent,
    BillingComponentKind,
    CostSource,
    StoredAccountingEvent,
)
from ..utils.usage_tracking import FALLBACK_USAGE_SOURCE
from . import accounting_schema

_ACCOUNTING_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")

_INSERT_ACCOUNTING_USAGE_SQL = """
INSERT INTO tokens_usage (
    timestamp, duration_ms, ttft_ms, prompt_tokens, completion_tokens, total_tokens,
    reasoning_tokens, cached_tokens, cost, gateway_model, operation, model,
    provider, request_id, is_estimated, cost_unavailable, cost_saved, api_key_id,
    accounting_event_id, accounting_kind, parent_accounting_event_id,
    usage_source, upstream_key_fingerprint, x_title,
    client_ip, client_user_agent, fallback_depth, native_costs
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_ACCOUNTING_OUTBOX_SQL = """
INSERT INTO accounting_outbox (
    event_id, schema_version, event_kind, billing_fingerprint, api_key_id,
    usage_cost_usd, total_tokens, cost_source, request_id, parent_event_id,
    http_method, route_template, occurred_at, created_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_ACCOUNTING_COMPONENT_SQL = """
INSERT INTO accounting_event_components (
    event_id, ordinal, component_kind, provider, model, operation,
    gateway_model, prompt_tokens, completion_tokens, total_tokens,
    reasoning_tokens, cached_tokens, cost_usd, cost_source,
    component_fingerprint
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_ACCOUNTING_LINK_SQL = """
INSERT INTO accounting_event_links (
    parent_event_id, ordinal, child_event_id, child_billing_fingerprint
) VALUES (?, ?, ?, ?)
"""

_SELECT_ACCOUNTING_USAGE_SQL = """
SELECT id, timestamp, duration_ms, ttft_ms, prompt_tokens, completion_tokens,
       total_tokens, reasoning_tokens, cached_tokens, cost, gateway_model,
       operation, model, provider, request_id, is_estimated, cost_unavailable,
       cost_saved, api_key_id, accounting_event_id, accounting_kind,
       parent_accounting_event_id, native_costs
FROM tokens_usage
WHERE accounting_event_id = ?
"""

_SELECT_ACCOUNTING_OUTBOX_SQL = """
SELECT event_id, schema_version, event_kind, billing_fingerprint, api_key_id,
       usage_cost_usd, total_tokens, cost_source, request_id, parent_event_id,
       http_method, route_template, occurred_at, created_at, projected_at,
       projection_attempts, last_attempt_at, last_error_code
FROM accounting_outbox
WHERE event_id = ?
"""

_SELECT_ACCOUNTING_SOURCE_AUDIT_PAGE_SQL = """
WITH outbox_ids(event_id) AS (
    SELECT event_id
    FROM accounting_outbox
    WHERE event_id COLLATE BINARY > :after_event_id
    ORDER BY event_id COLLATE BINARY
    LIMIT :limit
),
usage_ids(event_id) AS (
    SELECT accounting_event_id
    FROM tokens_usage
    WHERE accounting_event_id IS NOT NULL
      AND accounting_event_id COLLATE BINARY > :after_event_id
    ORDER BY accounting_event_id COLLATE BINARY
    LIMIT :limit
),
candidate_ids(event_id) AS (
    SELECT event_id
    FROM outbox_ids

    UNION

    SELECT event_id
    FROM usage_ids
),
page_ids(event_id) AS (
    SELECT event_id
    FROM candidate_ids
    ORDER BY event_id COLLATE BINARY
    LIMIT :limit
),
usage_summary AS (
    SELECT usage.accounting_event_id AS event_id,
           COUNT(*) AS usage_count,
           MIN(usage.id) AS usage_id,
           MIN(usage.duration_ms) AS usage_duration_ms,
           MIN(usage.ttft_ms) AS usage_ttft_ms,
           MIN(usage.prompt_tokens) AS usage_prompt_tokens,
           MIN(usage.completion_tokens) AS usage_completion_tokens,
           MIN(usage.accounting_kind) AS usage_kind,
           MIN(usage.api_key_id) AS usage_api_key_id,
           MIN(usage.cost) AS usage_cost,
           MIN(usage.native_costs) AS usage_native_costs,
           MIN(usage.total_tokens) AS usage_total_tokens,
           MIN(usage.reasoning_tokens) AS usage_reasoning_tokens,
           MIN(usage.cached_tokens) AS usage_cached_tokens,
           MIN(usage.gateway_model) AS usage_gateway_model,
           MIN(usage.operation) AS usage_operation,
           MIN(usage.model) AS usage_model,
           MIN(usage.provider) AS usage_provider,
           MIN(usage.is_estimated) AS usage_is_estimated,
           MIN(usage.cost_unavailable) AS usage_cost_unavailable,
           MIN(usage.cost_saved) AS usage_cost_saved,
           MIN(usage.parent_accounting_event_id) AS usage_parent_event_id,
           MIN(usage.timestamp) AS usage_timestamp,
           MIN(usage.request_id) AS usage_request_id
    FROM page_ids AS page
    CROSS JOIN tokens_usage AS usage
    WHERE usage.accounting_event_id = page.event_id
    GROUP BY usage.accounting_event_id
),
outgoing_link_summary AS (
    SELECT links.parent_event_id AS event_id,
           COUNT(*) AS outgoing_link_count,
           MIN(links.ordinal) AS minimum_ordinal,
           MAX(links.ordinal) AS maximum_ordinal,
           SUM(
               CASE
                   WHEN parent.event_id IS NULL
                     OR child.event_id IS NULL
                     OR child.parent_event_id IS NOT links.parent_event_id
                     OR child.billing_fingerprint IS NOT links.child_billing_fingerprint
                     OR child.api_key_id IS NOT parent.api_key_id
                       THEN 1
                   ELSE 0
               END
           ) AS invalid_outgoing_links
    FROM page_ids AS page
    CROSS JOIN accounting_event_links AS links
    LEFT JOIN accounting_outbox AS parent ON parent.event_id = links.parent_event_id
    LEFT JOIN accounting_outbox AS child ON child.event_id = links.child_event_id
    WHERE links.parent_event_id = page.event_id
    GROUP BY links.parent_event_id
)
SELECT page.event_id,
       outbox.event_id AS outbox_event_id,
       outbox.schema_version,
       outbox.event_kind,
       outbox.billing_fingerprint,
       outbox.api_key_id,
       outbox.usage_cost_usd,
       outbox.total_tokens AS outbox_total_tokens,
       outbox.cost_source,
       outbox.request_id AS outbox_request_id,
       outbox.parent_event_id,
       outbox.http_method,
       outbox.route_template,
       outbox.occurred_at,
       outbox.projected_at,
       outbox.projection_attempts,
       outbox.last_attempt_at,
       outbox.last_error_code,
       usage.usage_count,
       usage.usage_id,
       usage.usage_duration_ms,
       usage.usage_ttft_ms,
       usage.usage_prompt_tokens,
       usage.usage_completion_tokens,
       usage.usage_kind,
       usage.usage_api_key_id,
       usage.usage_cost,
       usage.usage_native_costs,
       usage.usage_total_tokens,
       usage.usage_reasoning_tokens,
       usage.usage_cached_tokens,
       usage.usage_gateway_model,
       usage.usage_operation,
       usage.usage_model,
       usage.usage_provider,
       usage.usage_is_estimated,
       usage.usage_cost_unavailable,
       usage.usage_cost_saved,
       usage.usage_parent_event_id,
       usage.usage_timestamp,
       usage.usage_request_id,
       parent.event_id AS parent_outbox_event_id,
       parent.event_kind AS parent_event_kind,
       parent.api_key_id AS parent_api_key_id,
       CASE WHEN expected_link.child_event_id IS NULL THEN NULL ELSE 1 END
           AS link_count,
       expected_link.parent_event_id AS link_parent_event_id,
       expected_link.child_billing_fingerprint AS link_fingerprint,
       outgoing.outgoing_link_count,
       outgoing.minimum_ordinal,
       outgoing.maximum_ordinal,
       outgoing.invalid_outgoing_links
FROM page_ids AS page
LEFT JOIN accounting_outbox AS outbox ON outbox.event_id = page.event_id
LEFT JOIN usage_summary AS usage ON usage.event_id = page.event_id
LEFT JOIN accounting_outbox AS parent ON parent.event_id = outbox.parent_event_id
LEFT JOIN accounting_event_links AS expected_link
       ON expected_link.parent_event_id = outbox.parent_event_id
      AND expected_link.child_event_id = page.event_id
LEFT JOIN outgoing_link_summary AS outgoing ON outgoing.event_id = page.event_id
ORDER BY page.event_id COLLATE BINARY
"""

_ACCOUNTING_SOURCE_AUDIT_SQL_TAIL = _SELECT_ACCOUNTING_SOURCE_AUDIT_PAGE_SQL[
    _SELECT_ACCOUNTING_SOURCE_AUDIT_PAGE_SQL.index("usage_summary AS (") :
]


def _accounting_source_audit_selected_sql(event_ids: tuple[str, ...]) -> str:
    values_sql = ", ".join(f"(:event_id_{ordinal})" for ordinal in range(len(event_ids)))
    tail = _ACCOUNTING_SOURCE_AUDIT_SQL_TAIL.replace(
        "ORDER BY page.event_id COLLATE BINARY",
        "WHERE outbox.event_id IS NOT NULL OR usage.event_id IS NOT NULL\n"
        "ORDER BY page.event_id COLLATE BINARY",
        1,
    )
    return f"WITH page_ids(event_id) AS (VALUES {values_sql}),\n" + tail


# Retention roots: projected events older than the cutoff that are no longer
# referenced by usage rows, are not children of a live rollup parent and whose
# rollup children (if any) are deletable as well. Children leave with their
# parent only, so a family is removed whole or not at all.
_SELECT_ACCOUNTING_RETENTION_ROOTS_SQL = """
SELECT o.event_id
FROM accounting_outbox AS o INDEXED BY ix_accounting_outbox_created
WHERE o.created_at < :cutoff
  AND o.projected_at IS NOT NULL AND o.projected_at < :cutoff
  AND NOT EXISTS (SELECT 1 FROM tokens_usage AS u WHERE u.accounting_event_id = o.event_id)
  AND NOT EXISTS (SELECT 1 FROM accounting_event_links AS l WHERE l.child_event_id = o.event_id)
  AND NOT EXISTS (SELECT 1 FROM accounting_outbox AS p WHERE p.event_id = o.parent_event_id)
  AND NOT EXISTS (
      SELECT 1 FROM accounting_event_links AS l
      JOIN accounting_outbox AS c ON c.event_id = l.child_event_id
      WHERE l.parent_event_id = o.event_id
        AND (
            c.created_at >= :cutoff
            OR c.projected_at IS NULL
            OR c.projected_at >= :cutoff
            OR EXISTS (
                SELECT 1 FROM tokens_usage AS u2 WHERE u2.accounting_event_id = c.event_id
            )
        )
  )
ORDER BY o.created_at, o.event_id
LIMIT :batch
"""


_SELECT_ACCOUNTING_SOURCE_AUDIT_EVENT_IDS_SQL = """
WITH outbox_ids(event_id) AS (
    SELECT event_id FROM accounting_outbox {outbox_index}
    WHERE event_id COLLATE BINARY > :after_event_id
      {outbox_time_clause}
    ORDER BY event_id COLLATE BINARY
    LIMIT :limit
),
usage_ids(event_id) AS (
    SELECT usage.accounting_event_id FROM tokens_usage AS usage {usage_index}
    WHERE usage.accounting_event_id IS NOT NULL
      AND usage.accounting_event_id COLLATE BINARY > :after_event_id
      {usage_time_clause}
    ORDER BY usage.accounting_event_id COLLATE BINARY
    LIMIT :limit
),
candidate_ids(event_id) AS (
    SELECT event_id FROM outbox_ids
    UNION
    SELECT event_id FROM usage_ids
)
SELECT event_id FROM candidate_ids
ORDER BY event_id COLLATE BINARY
LIMIT :limit
"""



def _accounting_error(code: AccountingErrorCode) -> AccountingError:
    return AccountingError(code)


def _raise_accounting_conflict() -> None:
    raise _accounting_error(AccountingErrorCode.FINGERPRINT_CONFLICT) from None


def _validate_accounting_event_id(value: object) -> str:
    if not isinstance(value, str) or value != value.strip():
        raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
    try:
        encoded = value.encode("ascii")
    except UnicodeEncodeError:
        raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT) from None
    if not 1 <= len(encoded) <= 255 or any(not 0x20 <= byte <= 0x7E for byte in encoded):
        raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
    return value


def _validate_accounting_fingerprint(value: object) -> str:
    if not isinstance(value, str) or _ACCOUNTING_FINGERPRINT_RE.fullmatch(value) is None:
        raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
    return value


def _normalize_accounting_datetime(value: object) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise _accounting_error(AccountingErrorCode.INVALID_CONTRACT)
    return value.astimezone(UTC)


def _parse_accounting_datetime(value: object) -> datetime:
    if not isinstance(value, str):
        _raise_accounting_conflict()
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        _raise_accounting_conflict()
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        _raise_accounting_conflict()
    normalized = parsed.astimezone(UTC)
    if normalized.isoformat() != value:
        _raise_accounting_conflict()
    return normalized


def _parse_optional_accounting_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    return _parse_accounting_datetime(value)


def _open_accounting_source_connection(db_path) -> sqlite3.Connection:
    conn = accounting_schema.open_accounting_runtime_connection(
        db_path,
        enable_foreign_keys=True,
    )
    conn.row_factory = sqlite3.Row
    return conn


def _close_accounting_source_connection(
    conn: sqlite3.Connection,
    *,
    primary_error: BaseException | None = None,
) -> None:
    try:
        conn.close()
    except BaseException as close_error:
        if primary_error is not None:
            if isinstance(primary_error, Exception) and not isinstance(
                close_error,
                Exception,
            ):
                raise
            return
        if isinstance(close_error, Exception):
            raise _accounting_error(AccountingErrorCode.SOURCE_WRITE_FAILED) from None
        raise


def _rollback_accounting_source_connection(
    conn: sqlite3.Connection,
    *,
    primary_error: BaseException,
) -> None:
    try:
        if conn.in_transaction:
            conn.rollback()
    except BaseException as rollback_error:
        if isinstance(primary_error, Exception) and not isinstance(
            rollback_error,
            Exception,
        ):
            raise


def _get_accounting_outbox_fingerprint(
    conn: sqlite3.Connection,
    event_id: str,
) -> str | None:
    row = conn.execute(
        "SELECT billing_fingerprint FROM accounting_outbox WHERE event_id = ?",
        (event_id,),
    ).fetchone()
    if row is None:
        return None
    fingerprint = row["billing_fingerprint"]
    if not isinstance(fingerprint, str) or _ACCOUNTING_FINGERPRINT_RE.fullmatch(fingerprint) is None:
        _raise_accounting_conflict()
    return fingerprint


def _insert_accounting_usage(
    conn: sqlite3.Connection,
    event: AccountingEvent,
) -> int:
    usage = event.usage
    usage_source = FALLBACK_USAGE_SOURCE if usage.is_estimated else None
    cursor = conn.execute(
        _INSERT_ACCOUNTING_USAGE_SQL,
        (
            event.occurred_at.isoformat(),
            usage.duration_ms,
            usage.ttft_ms,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            usage.reasoning_tokens,
            usage.cached_tokens,
            usage.cost,
            event.gateway_model,
            event.operation,
            event.model,
            event.provider,
            event.request_id,
            int(usage.is_estimated),
            int(usage.cost_unavailable),
            usage.cost_saved,
            event.api_key_id,
            event.event_id,
            event.kind.value,
            event.parent_event_id,
            usage_source,
            event.upstream_key_fingerprint,
            event.x_title,
            event.client_ip,
            event.client_user_agent,
            event.fallback_depth,
            json.dumps(usage.native_costs) if usage.native_costs else None,
        ),
    )
    usage_row_id = cursor.lastrowid
    if not isinstance(usage_row_id, int) or usage_row_id <= 0:
        _raise_accounting_conflict()
    return usage_row_id


_UPSERT_USAGE_HOURLY_SQL = """
INSERT INTO usage_hourly (
    hour, requests, prompt_tokens, completion_tokens, total_tokens,
    cost, cost_saved, duration_ms_sum, duration_count
) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(hour) DO UPDATE SET
    requests = requests + 1,
    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
    completion_tokens = completion_tokens + excluded.completion_tokens,
    total_tokens = total_tokens + excluded.total_tokens,
    cost = cost + excluded.cost,
    cost_saved = cost_saved + excluded.cost_saved,
    duration_ms_sum = duration_ms_sum + excluded.duration_ms_sum,
    duration_count = duration_count + excluded.duration_count
"""

_UPSERT_USAGE_LIFETIME_SQL = """
INSERT INTO usage_lifetime (
    id, requests, prompt_tokens, completion_tokens, total_tokens,
    cost, cost_saved, first_event_at
) VALUES (1, 1, ?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
    requests = requests + 1,
    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
    completion_tokens = completion_tokens + excluded.completion_tokens,
    total_tokens = total_tokens + excluded.total_tokens,
    cost = cost + excluded.cost,
    cost_saved = cost_saved + excluded.cost_saved,
    first_event_at = CASE
        WHEN first_event_at IS NULL OR excluded.first_event_at < first_event_at
        THEN excluded.first_event_at
        ELSE first_event_at
    END
"""


def _upsert_usage_aggregates(
    conn: sqlite3.Connection,
    event: AccountingEvent,
) -> None:
    """Fold one accepted event into the durable hourly/lifetime aggregates.

    Runs inside the accept_accounting_event transaction, strictly on the
    ACCEPTED path: duplicate re-deliveries roll back before the raw insert and
    therefore never reach this fold, so aggregates count each event once.
    """
    usage = event.usage
    occurred_at = event.occurred_at.isoformat()
    hour = occurred_at[:13] + ":00:00"
    duration_ms = usage.duration_ms if usage.duration_ms is not None else 0
    duration_count = 1 if usage.duration_ms is not None else 0
    conn.execute(
        _UPSERT_USAGE_HOURLY_SQL,
        (
            hour,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            usage.cost,
            usage.cost_saved,
            duration_ms,
            duration_count,
        ),
    )
    conn.execute(
        _UPSERT_USAGE_LIFETIME_SQL,
        (
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            usage.cost,
            usage.cost_saved,
            occurred_at,
        ),
    )


def _insert_accounting_outbox(
    conn: sqlite3.Connection,
    event: AccountingEvent,
    created_at: datetime,
) -> None:
    conn.execute(
        _INSERT_ACCOUNTING_OUTBOX_SQL,
        (
            event.event_id,
            event.version,
            event.kind.value,
            event.billing_fingerprint,
            event.api_key_id,
            event.usage.cost,
            event.usage.total_tokens,
            event.cost_source.value,
            event.request_id,
            event.parent_event_id,
            event.method,
            event.route_template,
            event.occurred_at.isoformat(),
            created_at.isoformat(),
        ),
    )


def _accounting_components_from_rows(
    rows: list[sqlite3.Row],
) -> tuple[BillingComponent, ...]:
    components: list[BillingComponent] = []
    try:
        for ordinal, row in enumerate(rows):
            if row["ordinal"] != ordinal:
                _raise_accounting_conflict()
            component = BillingComponent(
                provider=row["provider"],
                model=row["model"],
                usage=AccountingUsage(
                    prompt_tokens=row["prompt_tokens"],
                    completion_tokens=row["completion_tokens"],
                    total_tokens=row["total_tokens"],
                    reasoning_tokens=row["reasoning_tokens"],
                    cached_tokens=row["cached_tokens"],
                    cost=row["cost_usd"],
                ),
                cost_source=CostSource(row["cost_source"]),
                component_kind=BillingComponentKind(row["component_kind"]),
                operation=row["operation"],
                gateway_model=row["gateway_model"],
            )
            if component.billing_fingerprint != row["component_fingerprint"]:
                _raise_accounting_conflict()
            components.append(component)
        return tuple(components)
    except AccountingError as exc:
        if exc.code is AccountingErrorCode.FINGERPRINT_CONFLICT:
            raise
        _raise_accounting_conflict()
    except (IndexError, KeyError, TypeError, ValueError):
        _raise_accounting_conflict()


def _read_accounting_components(
    conn: sqlite3.Connection,
    event_id: str,
) -> tuple[BillingComponent, ...]:
    rows = conn.execute(
        """
        SELECT ordinal, component_kind, provider, model, operation,
               gateway_model, prompt_tokens, completion_tokens, total_tokens,
               reasoning_tokens, cached_tokens, cost_usd, cost_source,
               component_fingerprint
        FROM accounting_event_components
        WHERE event_id = ?
        ORDER BY ordinal
        """,
        (event_id,),
    ).fetchall()
    return _accounting_components_from_rows(rows)


def _accounting_links_from_rows(
    rows: list[sqlite3.Row],
    *,
    event_id: str,
    api_key_id: int | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    child_event_ids: list[str] = []
    child_fingerprints: list[str] = []
    for ordinal, row in enumerate(rows):
        if (
            row["ordinal"] != ordinal
            or row["stored_child_fingerprint"] is None
            or row["child_billing_fingerprint"] != row["stored_child_fingerprint"]
            or row["child_api_key_id"] != api_key_id
            or row["child_parent_event_id"] != event_id
        ):
            _raise_accounting_conflict()
        child_event_ids.append(row["child_event_id"])
        child_fingerprints.append(row["child_billing_fingerprint"])
    return tuple(child_event_ids), tuple(child_fingerprints)


def _read_accounting_links(
    conn: sqlite3.Connection,
    event_id: str,
    api_key_id: int | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    rows = conn.execute(
        """
        SELECT links.ordinal, links.child_event_id,
               links.child_billing_fingerprint,
               child.billing_fingerprint AS stored_child_fingerprint,
               child.api_key_id AS child_api_key_id,
               child.parent_event_id AS child_parent_event_id
        FROM accounting_event_links AS links
        LEFT JOIN accounting_outbox AS child
          ON child.event_id = links.child_event_id
        WHERE links.parent_event_id = ?
        ORDER BY links.ordinal
        """,
        (event_id,),
    ).fetchall()
    return _accounting_links_from_rows(
        rows,
        event_id=event_id,
        api_key_id=api_key_id,
    )


def _read_accounting_audit_manifests(
    conn: sqlite3.Connection,
    rows: list[sqlite3.Row],
) -> dict[
    str,
    tuple[
        tuple[BillingComponent, ...],
        tuple[str, ...],
        tuple[str, ...],
    ],
]:
    api_key_ids: dict[str, int | None] = {}
    try:
        for row in rows:
            if row["outbox_event_id"] is None:
                continue
            event_id = _validate_accounting_event_id(row["event_id"])
            if row["outbox_event_id"] != event_id or event_id in api_key_ids:
                _raise_accounting_conflict()
            api_key_ids[event_id] = row["api_key_id"]
    except AccountingError:
        _raise_accounting_conflict()
    except (IndexError, KeyError, TypeError):
        _raise_accounting_conflict()
    if not api_key_ids:
        return {}

    placeholders = ", ".join("?" for _ in api_key_ids)
    component_groups: dict[str, list[sqlite3.Row]] = {
        event_id: [] for event_id in api_key_ids
    }
    component_rows = conn.execute(
        f"""
        SELECT event_id, ordinal, component_kind, provider, model, operation,
               gateway_model, prompt_tokens, completion_tokens, total_tokens,
               reasoning_tokens, cached_tokens, cost_usd, cost_source,
               component_fingerprint
        FROM accounting_event_components
        WHERE event_id IN ({placeholders})
        ORDER BY event_id COLLATE BINARY, ordinal
        """,
        tuple(api_key_ids),
    ).fetchall()
    for component_row in component_rows:
        event_id = component_row["event_id"]
        if event_id not in component_groups:
            _raise_accounting_conflict()
        component_groups[event_id].append(component_row)

    link_groups: dict[str, list[sqlite3.Row]] = {
        event_id: [] for event_id in api_key_ids
    }
    link_rows = conn.execute(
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
        tuple(api_key_ids),
    ).fetchall()
    for link_row in link_rows:
        event_id = link_row["event_id"]
        if event_id not in link_groups:
            _raise_accounting_conflict()
        link_groups[event_id].append(link_row)

    manifests = {}
    try:
        for event_id, api_key_id in api_key_ids.items():
            child_event_ids, child_fingerprints = _accounting_links_from_rows(
                link_groups[event_id],
                event_id=event_id,
                api_key_id=api_key_id,
            )
            manifests[event_id] = (
                _accounting_components_from_rows(component_groups[event_id]),
                child_event_ids,
                child_fingerprints,
            )
        return manifests
    except AccountingError:
        _raise_accounting_conflict()
    except (IndexError, KeyError, TypeError, ValueError):
        _raise_accounting_conflict()


def _projection_mark_from_outbox(outbox: sqlite3.Row) -> AccountingProjectionMark:
    try:
        return AccountingProjectionMark(
            event_id=outbox["event_id"],
            billing_fingerprint=outbox["billing_fingerprint"],
            projected_at=_parse_optional_accounting_datetime(outbox["projected_at"]),
            projection_attempts=outbox["projection_attempts"],
            last_attempt_at=_parse_optional_accounting_datetime(outbox["last_attempt_at"]),
            last_error_code=(
                None
                if outbox["last_error_code"] is None
                else AccountingErrorCode(outbox["last_error_code"])
            ),
        )
    except AccountingError:
        _raise_accounting_conflict()
    except (TypeError, ValueError):
        _raise_accounting_conflict()


def _source_audit_count(value: object) -> int:
    if value is None:
        return 0
    if type(value) is not int or value <= 0:
        _raise_accounting_conflict()
    return value


def _source_audit_parent_link_state(
    row: sqlite3.Row,
    *,
    billing_fingerprint: str,
    api_key_id: int | None,
    parent_event_id: str | None,
) -> AccountingParentLinkState:
    link_count = _source_audit_count(row["link_count"])
    if parent_event_id is None:
        if link_count != 0:
            _raise_accounting_conflict()
        return AccountingParentLinkState.NOT_APPLICABLE

    if row["parent_outbox_event_id"] is None:
        if link_count != 0:
            _raise_accounting_conflict()
        return AccountingParentLinkState.UNROLLED

    if (
        row["parent_outbox_event_id"] != parent_event_id
        or row["parent_event_kind"] != AccountingEventKind.ROLLUP.value
        or row["parent_api_key_id"] != api_key_id
        or link_count != 1
        or row["link_parent_event_id"] != parent_event_id
        or row["link_fingerprint"] != billing_fingerprint
    ):
        _raise_accounting_conflict()
    return AccountingParentLinkState.LINKED


def _validate_source_audit_outgoing_manifest(
    row: sqlite3.Row,
    *,
    event_kind: AccountingEventKind,
) -> None:
    outgoing_count = _source_audit_count(row["outgoing_link_count"])
    if event_kind is AccountingEventKind.CHARGE:
        if outgoing_count != 0:
            _raise_accounting_conflict()
        return

    invalid_count = row["invalid_outgoing_links"]
    minimum_ordinal = row["minimum_ordinal"]
    maximum_ordinal = row["maximum_ordinal"]
    if (
        outgoing_count == 0
        or type(invalid_count) is not int
        or invalid_count != 0
        or type(minimum_ordinal) is not int
        or minimum_ordinal != 0
        or type(maximum_ordinal) is not int
        or maximum_ordinal != outgoing_count - 1
    ):
        _raise_accounting_conflict()


def _source_audit_row_from_db(
    row: sqlite3.Row,
    *,
    components: tuple[BillingComponent, ...],
    child_event_ids: tuple[str, ...],
    child_fingerprints: tuple[str, ...],
) -> AccountingSourceAuditRow:
    try:
        event_id = _validate_accounting_event_id(row["event_id"])
        usage_count = _source_audit_count(row["usage_count"])
        link_count = _source_audit_count(row["link_count"])

        if row["outbox_event_id"] is None:
            if (
                usage_count != 1
                or link_count != 0
                or _source_audit_count(row["outgoing_link_count"]) != 0
            ):
                _raise_accounting_conflict()
            usage_parent_event_id = row["usage_parent_event_id"]
            if usage_parent_event_id is not None:
                _validate_accounting_event_id(usage_parent_event_id)
            usage_total_tokens = row["usage_total_tokens"]
            if (
                isinstance(usage_total_tokens, bool)
                or not isinstance(usage_total_tokens, int)
                or usage_total_tokens < 0
            ):
                _raise_accounting_conflict()
            _parse_accounting_datetime(row["usage_timestamp"])
            return AccountingSourceAuditRow(
                event_id=event_id,
                row_kind=AccountingSourceAuditKind.USAGE_WITHOUT_OUTBOX,
                event_kind=AccountingEventKind(row["usage_kind"]),
                billing_fingerprint=None,
                api_key_id=row["usage_api_key_id"],
                spend_usd=row["usage_cost"],
                projected_at=None,
                usage_present=True,
                parent_link_state=AccountingParentLinkState.NOT_APPLICABLE,
            )

        if row["outbox_event_id"] != event_id or usage_count > 1:
            _raise_accounting_conflict()
        projection_mark = _projection_mark_from_outbox(row)
        event_kind = AccountingEventKind(row["event_kind"])
        cost_source = CostSource(row["cost_source"])
        total_tokens = row["outbox_total_tokens"]
        if (
            isinstance(total_tokens, bool)
            or not isinstance(total_tokens, int)
            or total_tokens < 0
        ):
            _raise_accounting_conflict()
        if event_kind is AccountingEventKind.ROLLUP:
            if (
                cost_source is not CostSource.RECEIPT_ROLLUP
                or row["usage_cost_usd"] != 0
                or total_tokens != 0
                or components
                or not child_event_ids
            ):
                _raise_accounting_conflict()
        elif (
            cost_source is CostSource.RECEIPT_ROLLUP
            or child_event_ids
            or bool(components) != (cost_source is CostSource.COMPONENT_SUM)
        ):
            _raise_accounting_conflict()
        _validate_source_audit_outgoing_manifest(row, event_kind=event_kind)

        _parse_accounting_datetime(row["occurred_at"])
        parent_event_id = row["parent_event_id"]
        if parent_event_id is not None:
            parent_event_id = _validate_accounting_event_id(parent_event_id)

        if usage_count == 1:
            event = _accounting_event_from_rows(
                {
                    "event_id": event_id,
                    "schema_version": row["schema_version"],
                    "event_kind": row["event_kind"],
                    "billing_fingerprint": row["billing_fingerprint"],
                    "api_key_id": row["api_key_id"],
                    "usage_cost_usd": row["usage_cost_usd"],
                    "total_tokens": total_tokens,
                    "cost_source": row["cost_source"],
                    "request_id": row["outbox_request_id"],
                    "parent_event_id": parent_event_id,
                    "http_method": row["http_method"],
                    "route_template": row["route_template"],
                    "occurred_at": row["occurred_at"],
                },
                {
                    "id": row["usage_id"],
                    "timestamp": row["usage_timestamp"],
                    "duration_ms": row["usage_duration_ms"],
                    "ttft_ms": row["usage_ttft_ms"],
                    "prompt_tokens": row["usage_prompt_tokens"],
                    "completion_tokens": row["usage_completion_tokens"],
                    "total_tokens": row["usage_total_tokens"],
                    "reasoning_tokens": row["usage_reasoning_tokens"],
                    "cached_tokens": row["usage_cached_tokens"],
                    "cost": row["usage_cost"],
                    "native_costs": row["usage_native_costs"],
                    "gateway_model": row["usage_gateway_model"],
                    "operation": row["usage_operation"],
                    "model": row["usage_model"],
                    "provider": row["usage_provider"],
                    "request_id": row["usage_request_id"],
                    "is_estimated": row["usage_is_estimated"],
                    "cost_unavailable": row["usage_cost_unavailable"],
                    "cost_saved": row["usage_cost_saved"],
                    "api_key_id": row["usage_api_key_id"],
                    "accounting_event_id": event_id,
                    "accounting_kind": row["usage_kind"],
                    "parent_accounting_event_id": row["usage_parent_event_id"],
                },
                components=components,
                child_event_ids=child_event_ids,
                child_fingerprints=child_fingerprints,
            )
            event_kind = event.kind
            parent_event_id = event.parent_event_id

        parent_link_state = _source_audit_parent_link_state(
            row,
            billing_fingerprint=projection_mark.billing_fingerprint,
            api_key_id=row["api_key_id"],
            parent_event_id=parent_event_id,
        )
        return AccountingSourceAuditRow(
            event_id=event_id,
            row_kind=AccountingSourceAuditKind.OUTBOX,
            event_kind=event_kind,
            billing_fingerprint=projection_mark.billing_fingerprint,
            api_key_id=row["api_key_id"],
            spend_usd=row["usage_cost_usd"],
            projected_at=projection_mark.projected_at,
            usage_present=usage_count == 1,
            parent_link_state=parent_link_state,
        )
    except AccountingError:
        _raise_accounting_conflict()
    except (KeyError, TypeError, ValueError):
        _raise_accounting_conflict()


def _read_projection_metadata(
    outbox: sqlite3.Row,
) -> tuple[datetime, datetime | None, int, datetime | None, AccountingErrorCode | None]:
    mark = _projection_mark_from_outbox(outbox)
    return (
        _parse_accounting_datetime(outbox["created_at"]),
        mark.projected_at,
        mark.projection_attempts,
        mark.last_attempt_at,
        mark.last_error_code,
    )


def _read_accounting_projection_mark(
    conn: sqlite3.Connection,
    event_id: str,
) -> AccountingProjectionMark | None:
    outbox = conn.execute(_SELECT_ACCOUNTING_OUTBOX_SQL, (event_id,)).fetchone()
    if outbox is None:
        return None
    return _projection_mark_from_outbox(outbox)


def _read_retained_accounting_event(
    conn: sqlite3.Connection,
    outbox: sqlite3.Row,
    fallback_event: AccountingEvent,
) -> StoredAccountingEvent:
    created_at, projected_at, attempts, last_attempt_at, last_error_code = _read_projection_metadata(outbox)
    if projected_at is None:
        _raise_accounting_conflict()
    persisted_envelope = (
        outbox["event_id"],
        outbox["schema_version"],
        outbox["event_kind"],
        outbox["billing_fingerprint"],
        outbox["api_key_id"],
        outbox["usage_cost_usd"],
        outbox["total_tokens"],
        outbox["cost_source"],
        outbox["parent_event_id"],
        outbox["http_method"],
        outbox["route_template"],
    )
    incoming_envelope = (
        fallback_event.event_id,
        fallback_event.version,
        fallback_event.kind.value,
        fallback_event.billing_fingerprint,
        fallback_event.api_key_id,
        fallback_event.usage.cost,
        fallback_event.usage.total_tokens,
        fallback_event.cost_source.value,
        fallback_event.parent_event_id,
        fallback_event.method,
        fallback_event.route_template,
    )
    if persisted_envelope != incoming_envelope:
        _raise_accounting_conflict()
    persisted_components = _read_accounting_components(conn, fallback_event.event_id)
    if tuple(component.billing_fingerprint for component in persisted_components) != tuple(
        component.billing_fingerprint for component in fallback_event.components
    ):
        _raise_accounting_conflict()
    child_event_ids, child_fingerprints = _read_accounting_links(
        conn,
        fallback_event.event_id,
        fallback_event.api_key_id,
    )
    if child_event_ids != fallback_event.child_event_ids or child_fingerprints != fallback_event.child_fingerprints:
        _raise_accounting_conflict()
    retained_event = replace(
        fallback_event,
        occurred_at=_parse_accounting_datetime(outbox["occurred_at"]),
        request_id=outbox["request_id"],
    )
    if retained_event.billing_fingerprint != outbox["billing_fingerprint"]:
        _raise_accounting_conflict()
    return StoredAccountingEvent(
        event=retained_event,
        usage_row_id=None,
        created_at=created_at,
        projected_at=projected_at,
        projection_attempts=attempts,
        last_attempt_at=last_attempt_at,
        last_error_code=last_error_code,
    )


def _accounting_event_from_rows(
    outbox,
    usage_row,
    *,
    components: tuple[BillingComponent, ...],
    child_event_ids: tuple[str, ...],
    child_fingerprints: tuple[str, ...],
) -> AccountingEvent:
    try:
        if type(usage_row["is_estimated"]) is not int or usage_row["is_estimated"] not in (0, 1):
            _raise_accounting_conflict()
        if (
            type(usage_row["cost_unavailable"]) is not int
            or usage_row["cost_unavailable"] not in (0, 1)
        ):
            _raise_accounting_conflict()
        if (
            usage_row["accounting_event_id"] != outbox["event_id"]
            or usage_row["accounting_kind"] != outbox["event_kind"]
            or usage_row["parent_accounting_event_id"] != outbox["parent_event_id"]
            or usage_row["request_id"] != outbox["request_id"]
            or usage_row["api_key_id"] != outbox["api_key_id"]
            or usage_row["timestamp"] != outbox["occurred_at"]
        ):
            _raise_accounting_conflict()

        event = AccountingEvent(
            version=outbox["schema_version"],
            event_id=outbox["event_id"],
            kind=AccountingEventKind(outbox["event_kind"]),
            api_key_id=outbox["api_key_id"],
            method=outbox["http_method"],
            route_template=outbox["route_template"],
            operation=usage_row["operation"],
            gateway_model=usage_row["gateway_model"],
            provider=usage_row["provider"],
            model=usage_row["model"],
            usage=AccountingUsage(
                prompt_tokens=usage_row["prompt_tokens"],
                completion_tokens=usage_row["completion_tokens"],
                total_tokens=usage_row["total_tokens"],
                reasoning_tokens=usage_row["reasoning_tokens"],
                cached_tokens=usage_row["cached_tokens"],
                cost=usage_row["cost"],
                native_costs=tuple(json.loads(usage_row["native_costs"])) if usage_row["native_costs"] else (),
                cost_saved=usage_row["cost_saved"],
                duration_ms=usage_row["duration_ms"],
                ttft_ms=usage_row["ttft_ms"],
                is_estimated=bool(usage_row["is_estimated"]),
                cost_unavailable=bool(usage_row["cost_unavailable"]),
            ),
            cost_source=CostSource(outbox["cost_source"]),
            occurred_at=_parse_accounting_datetime(outbox["occurred_at"]),
            request_id=outbox["request_id"],
            parent_event_id=outbox["parent_event_id"],
            components=components,
            child_event_ids=child_event_ids,
            child_fingerprints=child_fingerprints,
        )
        if (
            event.billing_fingerprint != outbox["billing_fingerprint"]
            or event.usage.cost != outbox["usage_cost_usd"]
            or event.usage.total_tokens != outbox["total_tokens"]
        ):
            _raise_accounting_conflict()
        return event
    except AccountingError as exc:
        if exc.code is AccountingErrorCode.FINGERPRINT_CONFLICT:
            raise
        _raise_accounting_conflict()
    except (KeyError, TypeError, ValueError):
        _raise_accounting_conflict()


def _read_stored_accounting_event(
    conn: sqlite3.Connection,
    event_id: str,
    fallback_event: AccountingEvent | None = None,
) -> StoredAccountingEvent | None:
    outbox = conn.execute(_SELECT_ACCOUNTING_OUTBOX_SQL, (event_id,)).fetchone()
    if outbox is None:
        return None
    usage_rows = conn.execute(_SELECT_ACCOUNTING_USAGE_SQL, (event_id,)).fetchall()
    if not usage_rows and fallback_event is not None:
        try:
            return _read_retained_accounting_event(conn, outbox, fallback_event)
        except AccountingError as exc:
            if exc.code is AccountingErrorCode.FINGERPRINT_CONFLICT:
                raise
            _raise_accounting_conflict()
        except (TypeError, ValueError):
            _raise_accounting_conflict()
    if not usage_rows:
        mark = _projection_mark_from_outbox(outbox)
        if mark.projected_at is not None:
            return None
    if len(usage_rows) != 1:
        _raise_accounting_conflict()
    usage_row = usage_rows[0]
    components = _read_accounting_components(conn, event_id)
    child_event_ids, child_fingerprints = _read_accounting_links(
        conn,
        event_id,
        outbox["api_key_id"],
    )
    event = _accounting_event_from_rows(
        outbox,
        usage_row,
        components=components,
        child_event_ids=child_event_ids,
        child_fingerprints=child_fingerprints,
    )
    try:
        created_at, projected_at, attempts, last_attempt_at, last_error_code = _read_projection_metadata(outbox)
        return StoredAccountingEvent(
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


def _accepted_event_matches(
    stored_event: StoredAccountingEvent,
    incoming_event: AccountingEvent,
) -> bool:
    return (
        stored_event.billing_fingerprint == incoming_event.billing_fingerprint
        and tuple(
            component.billing_fingerprint
            for component in stored_event.event.components
        )
        == tuple(
            component.billing_fingerprint
            for component in incoming_event.components
        )
        and stored_event.event.child_event_ids == incoming_event.child_event_ids
        and stored_event.event.child_fingerprints
        == incoming_event.child_fingerprints
    )
