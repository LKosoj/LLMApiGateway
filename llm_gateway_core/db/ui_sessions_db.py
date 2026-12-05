"""Persistent state for browser UI session revocation.

The tables live in ``api_keys.db`` next to the keys they authenticate, but
the store is independent of ``ApiKeysDB``: it owns its schema and connections.
Methods are synchronous and are called via ``asyncio.to_thread``.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from ..config.paths import resolve_db_dir
from .write_batcher import apply_runtime_pragmas

logger = logging.getLogger(__name__)


class UiSessionsDB:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or resolve_db_dir(__file__) / "api_keys.db"
        os.makedirs(self.db_path.parent, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        apply_runtime_pragmas(conn)
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ui_session_revocations (
                    nonce_hash TEXT PRIMARY KEY,
                    expires_at INTEGER NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ui_session_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    generation INTEGER NOT NULL
                )
            """)
            conn.execute(
                "INSERT OR IGNORE INTO ui_session_state (id, generation) VALUES (1, 0)"
            )
            conn.commit()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            logger.warning(
                "Could not tighten permissions on UI sessions database %s", self.db_path
            )

    def load_state(self, *, now: int) -> tuple[int, dict[str, int]]:
        """Return the session generation and the unexpired revoked nonce hashes."""
        with closing(self._connect()) as conn:
            generation_row = conn.execute(
                "SELECT generation FROM ui_session_state WHERE id = 1"
            ).fetchone()
            if generation_row is None:
                raise RuntimeError("ui_session_state row is missing")
            rows = conn.execute(
                "SELECT nonce_hash, expires_at FROM ui_session_revocations "
                "WHERE expires_at > ?",
                (now,),
            ).fetchall()
        return int(generation_row[0]), {str(row[0]): int(row[1]) for row in rows}

    def insert_revocation(self, nonce_hash: str, expires_at: int) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO ui_session_revocations (nonce_hash, expires_at) "
                "VALUES (?, ?) "
                "ON CONFLICT(nonce_hash) DO UPDATE SET "
                "expires_at = MAX(expires_at, excluded.expires_at)",
                (nonce_hash, expires_at),
            )
            conn.commit()

    def increment_generation(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "UPDATE ui_session_state SET generation = generation + 1 "
                "WHERE id = 1 RETURNING generation"
            ).fetchone()
            if row is None:
                raise RuntimeError("ui_session_state row is missing")
            conn.commit()
        return int(row[0])

    def delete_expired_revocations(self, *, now: int) -> int:
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "DELETE FROM ui_session_revocations WHERE expires_at <= ?", (now,)
            )
            conn.commit()
        return cursor.rowcount
