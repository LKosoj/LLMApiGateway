import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from llm_gateway_core.db.ui_sessions_db import UiSessionsDB
from llm_gateway_core.services import ui_session_revocations as revocations_module
from llm_gateway_core.services.ui_session_revocations import (
    SESSION_TTL_SECONDS,
    UiSessionRevocations,
    hash_session_nonce,
)


def _fetch_all(db: UiSessionsDB, query: str) -> list[tuple]:
    with closing(sqlite3.connect(db.db_path)) as conn:
        return conn.execute(query).fetchall()


def test_revocation_survives_restart():
    db = UiSessionsDB()
    UiSessionRevocations.load(db, now=1_000).revoke("nonce-a")

    reloaded = UiSessionRevocations.load(UiSessionsDB(), now=1_000)

    assert reloaded.is_revoked("nonce-a")
    assert not reloaded.is_revoked("nonce-b")


def test_generation_survives_restart():
    sessions = UiSessionRevocations.load(UiSessionsDB(), now=1_000)
    assert sessions.bump_generation() == 1
    assert sessions.bump_generation() == 2

    assert UiSessionRevocations.load(UiSessionsDB(), now=1_000).generation == 2


def test_purge_expired_removes_db_rows_and_memory_entries():
    db = UiSessionsDB()
    sessions = UiSessionRevocations.load(db, now=1_000)
    with patch.object(revocations_module.time, "time", return_value=1_000):
        sessions.revoke("old-nonce")
    sessions.revoke("fresh-nonce")

    deleted = sessions.purge_expired(now=1_000 + SESSION_TTL_SECONDS)

    assert deleted == 1
    assert not sessions.is_revoked("old-nonce")
    assert sessions.is_revoked("fresh-nonce")
    rows = _fetch_all(db, "SELECT nonce_hash FROM ui_session_revocations")
    assert rows == [(hash_session_nonce("fresh-nonce"),)]


def test_load_skips_expired_revocations():
    db = UiSessionsDB()
    with patch.object(revocations_module.time, "time", return_value=1_000):
        UiSessionRevocations.load(db, now=1_000).revoke("old-nonce")

    reloaded = UiSessionRevocations.load(db, now=1_000 + SESSION_TTL_SECONDS)

    assert not reloaded.is_revoked("old-nonce")


def test_db_failure_on_revoke_is_raised_and_memory_unchanged():
    db = UiSessionsDB()
    sessions = UiSessionRevocations.load(db, now=1_000)

    with patch.object(
        db,
        "insert_revocation",
        side_effect=sqlite3.OperationalError("database is locked"),
    ):
        with pytest.raises(sqlite3.OperationalError):
            sessions.revoke("nonce-a")
    with patch.object(
        db,
        "increment_generation",
        side_effect=sqlite3.OperationalError("database is locked"),
    ):
        with pytest.raises(sqlite3.OperationalError):
            sessions.bump_generation()

    assert not sessions.is_revoked("nonce-a")
    assert sessions.generation == 0


def test_nonce_is_stored_hashed():
    db = UiSessionsDB()
    UiSessionRevocations.load(db, now=1_000).revoke("raw-nonce-value")

    rows = _fetch_all(db, "SELECT nonce_hash FROM ui_session_revocations")

    assert rows == [(hash_session_nonce("raw-nonce-value"),)]
    assert "raw-nonce-value" not in repr(rows)


def test_init_db_is_idempotent_and_seeds_generation_zero():
    UiSessionsDB()
    db = UiSessionsDB()

    rows = _fetch_all(db, "SELECT id, generation FROM ui_session_state")

    assert rows == [(1, 0)]


def test_store_lives_in_api_keys_db_independently_of_api_keys_db_class():
    from llm_gateway_core.db.api_keys_db import ApiKeysDB

    sessions_db = UiSessionsDB()
    api_keys_db = ApiKeysDB()

    assert sessions_db.db_path == api_keys_db.db_path
    tables = {row[0] for row in _fetch_all(sessions_db, "SELECT name FROM sqlite_master")}
    assert {"api_keys", "ui_session_revocations", "ui_session_state"} <= tables
