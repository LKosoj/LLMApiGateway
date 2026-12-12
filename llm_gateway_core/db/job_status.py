"""Last known state of an asynchronous provider job (video, PDF), seen while the client polls.

The gateway does not poll providers itself: the state is written when the client asks for
the job, so it freezes once the client stops asking.
"""

import sqlite3
from collections.abc import Mapping

STATUS_COLUMNS = ("status", "status_error", "status_updated_at")
ERROR_TEXT_LIMIT = 500


def add_status_columns(connection: sqlite3.Connection, table: str) -> None:
    existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    for column in STATUS_COLUMNS:
        if column not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")


def observe_job_status(
    payload: object, *, success: frozenset[str], failure: frozenset[str],
) -> tuple[str, str | None] | None:
    """Map a provider answer to ``completed``/``failed``/``running`` plus its error text.

    Returns None when the answer carries no status string, so nothing is recorded.
    """
    if not isinstance(payload, Mapping):
        return None
    raw = payload.get("status")
    if not isinstance(raw, str) or not raw.strip():
        return None
    raw = raw.strip().lower()
    if raw in success:
        return "completed", None
    if raw not in failure:
        return "running", None
    error = payload.get("error")
    if isinstance(error, Mapping):
        error = error.get("message")
    if not isinstance(error, str) or not error.strip():
        message = payload.get("message")
        error = message if isinstance(message, str) else None
    return "failed", error.strip()[:ERROR_TEXT_LIMIT] if error and error.strip() else None
