"""Persist the client that owns an asynchronous PDF conversion job."""

import asyncio
import os
import sqlite3
from contextlib import closing
from datetime import datetime, UTC
from pathlib import Path

from ..config.paths import resolve_db_dir
from .write_batcher import apply_runtime_pragmas


class PdfJobsDB:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or resolve_db_dir() / "llmgateway_pdf_jobs.db"
        os.makedirs(self.db_path.parent, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS pdf_jobs (
                    provider TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    gateway_model TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (provider, job_id)
                )
            """)
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        apply_runtime_pragmas(connection)
        return connection

    async def create(self, provider: str, job_id: str, owner: str, gateway_model: str) -> dict:
        """Record the job owner once and return the stored row, which keeps the first owner."""
        created_at = datetime.now(UTC).isoformat()

        def insert():
            with closing(self._connect()) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute(
                    "INSERT OR IGNORE INTO pdf_jobs VALUES (?, ?, ?, ?, ?)",
                    (provider, job_id, owner, gateway_model, created_at),
                )
                connection.commit()
                row = connection.execute(
                    "SELECT * FROM pdf_jobs WHERE provider = ? AND job_id = ?",
                    (provider, job_id),
                ).fetchone()
                return dict(row)

        return await asyncio.to_thread(insert)

    async def get(self, provider: str, job_id: str, owner: str) -> dict | None:
        def read():
            with closing(self._connect()) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute(
                    "SELECT * FROM pdf_jobs WHERE provider = ? AND job_id = ? AND owner = ?",
                    (provider, job_id, owner),
                ).fetchone()
                return None if row is None else dict(row)

        return await asyncio.to_thread(read)
