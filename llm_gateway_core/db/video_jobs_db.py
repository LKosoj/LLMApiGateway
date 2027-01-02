"""Persist the provider selected for an asynchronous video task."""

import asyncio
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, UTC
from pathlib import Path
from uuid import uuid4

from ..config.paths import resolve_db_dir
from .job_status import add_status_columns
from .write_batcher import apply_runtime_pragmas


# A frozen charge means the provider reported the task completed.
EFFECTIVE_STATUS_SQL = "CASE WHEN billing_payload IS NOT NULL THEN 'completed' ELSE COALESCE(status, 'unknown') END"


def _row_to_job(row: sqlite3.Row) -> dict:
    job = dict(row)
    job["route"] = json.loads(job["route"])
    job["billing_payload"] = json.loads(job["billing_payload"]) if job["billing_payload"] else None
    return job


class VideoJobsDB:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or resolve_db_dir() / "llmgateway_video_jobs.db"
        os.makedirs(self.db_path.parent, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS video_jobs (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    gateway_model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    route TEXT NOT NULL,
                    upstream_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    billing_payload TEXT,
                    UNIQUE(owner, provider, upstream_id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS video_requests (
                    owner TEXT NOT NULL, request_id TEXT NOT NULL, job_id TEXT NOT NULL,
                    PRIMARY KEY(owner, request_id, job_id)
                )
            """)
            add_status_columns(connection, "video_jobs")
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        apply_runtime_pragmas(connection)
        return connection

    async def create(self, owner: str, gateway_model: str, route: dict, upstream_id: str,
                     request_id: str | None = None) -> dict:
        job = {
            "id": f"video_{uuid4().hex}",
            "owner": owner,
            "gateway_model": gateway_model,
            "route": route,
            "upstream_id": upstream_id,
            "created_at": datetime.now(UTC).isoformat(),
            "billing_payload": None,
        }

        def insert():
            with closing(self._connect()) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute(
                    "INSERT OR IGNORE INTO video_jobs "
                    "(id, owner, gateway_model, provider, route, upstream_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (job["id"], owner, gateway_model, route["provider"], json.dumps(route), upstream_id, job["created_at"]),
                )
                row = connection.execute(
                    "SELECT * FROM video_jobs WHERE owner = ? AND provider = ? AND upstream_id = ?",
                    (owner, route["provider"], upstream_id),
                ).fetchone()
                if request_id:
                    connection.execute(
                        "INSERT OR IGNORE INTO video_requests VALUES (?, ?, ?)", (owner, request_id, row["id"]),
                    )
                connection.commit()
                return _row_to_job(row)

        return await asyncio.to_thread(insert)

    async def get(self, job_id: str, owner: str) -> dict | None:
        def read():
            with closing(self._connect()) as connection:
                connection.row_factory = sqlite3.Row
                resolved_id = job_id
                if job_id.startswith("request_"):
                    matches = connection.execute(
                        "SELECT job_id FROM video_requests WHERE owner = ? AND request_id = ? LIMIT 2",
                        (owner, job_id),
                    ).fetchall()
                    if len(matches) != 1:
                        return None
                    resolved_id = matches[0]["job_id"]
                row = connection.execute(
                    "SELECT * FROM video_jobs WHERE id = ? AND owner = ?", (resolved_id, owner),
                ).fetchone()
                if row is None:
                    return None
                return _row_to_job(row)

        return await asyncio.to_thread(read)

    async def freeze_billing(self, job_id: str, payload: dict) -> dict:
        """Keep one immutable billing observation for deduplicated polling charges."""
        def freeze():
            with closing(self._connect()) as connection:
                connection.execute(
                    "UPDATE video_jobs SET billing_payload = ? WHERE id = ? AND billing_payload IS NULL",
                    (json.dumps(payload), job_id),
                )
                connection.commit()
                row = connection.execute(
                    "SELECT billing_payload FROM video_jobs WHERE id = ?", (job_id,),
                ).fetchone()
                if row is None or row[0] is None:
                    raise KeyError(f"Video job not found: {job_id}")
                return json.loads(row[0])

        return await asyncio.to_thread(freeze)

    async def record_status(self, job_id: str, status: str, error: str | None) -> None:
        """Remember the task state from the latest provider answer."""
        def write():
            with closing(self._connect()) as connection:
                connection.execute(
                    "UPDATE video_jobs SET status = ?, status_error = ?, status_updated_at = ? WHERE id = ?",
                    (status, error, datetime.now(UTC).isoformat(), job_id),
                )
                connection.commit()

        await asyncio.to_thread(write)

    async def list_recent(self, limit: int, *, status: str | None = None) -> list[dict]:
        """Newest jobs first, without route and billing payload (read-only, for the admin jobs page)."""
        where, params = ("", ()) if status is None else (f"WHERE {EFFECTIVE_STATUS_SQL} = ? ", (status,))

        def read():
            with closing(self._connect()) as connection:
                connection.row_factory = sqlite3.Row
                rows = connection.execute(
                    "SELECT id, owner, gateway_model, provider, upstream_id, created_at, "
                    f"{EFFECTIVE_STATUS_SQL} AS status, status_error, status_updated_at "
                    f"FROM video_jobs {where}ORDER BY created_at DESC, id DESC LIMIT ?",
                    (*params, limit),
                ).fetchall()
                return [dict(row) for row in rows]

        return await asyncio.to_thread(read)
