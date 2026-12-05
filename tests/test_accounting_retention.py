from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, UTC
from pathlib import Path

import pytest

from llm_gateway_core.db.tokens_usage_db import TokensUsageDB
from llm_gateway_core.services.accounting import AccountingParentLinkState
from tests.test_accounting_source_repository import _charge, _rollup

CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
OLD = CUTOFF - timedelta(days=10)
RECENT = CUTOFF + timedelta(days=1)


@pytest.fixture
def source_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TokensUsageDB:
    monkeypatch.setenv("GATEWAY_DB_DIR", str(tmp_path))
    return TokensUsageDB(db_filename="retention-source.db")


def _set_state(
    db: TokensUsageDB,
    event_id: str,
    *,
    created_at: datetime = OLD,
    projected_at: datetime | None = OLD,
    drop_usage: bool = True,
) -> None:
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(
            "UPDATE accounting_outbox SET created_at = ?, projected_at = ? WHERE event_id = ?",
            (
                created_at.isoformat(),
                projected_at.isoformat() if projected_at is not None else None,
                event_id,
            ),
        )
        if drop_usage:
            conn.execute("DELETE FROM tokens_usage WHERE accounting_event_id = ?", (event_id,))


def _outbox_ids(db: TokensUsageDB) -> set[str]:
    with sqlite3.connect(db.db_path) as conn:
        return {row[0] for row in conn.execute("SELECT event_id FROM accounting_outbox")}


def _accept_family(db: TokensUsageDB, parent_id: str, child_ids: tuple[str, ...]) -> None:
    children = tuple(_charge(child_id, parent_event_id=parent_id) for child_id in child_ids)
    for child in children:
        db.accept_accounting_event(child)
    db.accept_accounting_event(_rollup(parent_id, children))


def test_cleanup_deletes_projected_family_in_fk_order(source_db: TokensUsageDB) -> None:
    _accept_family(source_db, "family-parent", ("family-child-a", "family-child-b"))
    for event_id in ("family-parent", "family-child-a", "family-child-b"):
        _set_state(source_db, event_id)

    assert source_db.cleanup_accounting_records(cutoff=CUTOFF) == 3

    with sqlite3.connect(source_db.db_path) as conn:
        for table in ("accounting_outbox", "accounting_event_components", "accounting_event_links"):
            assert conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] == 0
        conn.execute("PRAGMA foreign_keys = ON")
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize(
    "child_state",
    (
        {"created_at": RECENT, "projected_at": RECENT},
        {"projected_at": None},
    ),
    ids=("recent-child", "pending-child"),
)
def test_cleanup_keeps_family_when_any_child_is_recent_or_pending(
    source_db: TokensUsageDB,
    child_state: dict[str, datetime | None],
) -> None:
    _accept_family(source_db, "kept-parent", ("kept-child-a", "kept-child-b"))
    _set_state(source_db, "kept-parent")
    _set_state(source_db, "kept-child-a")
    _set_state(source_db, "kept-child-b", **child_state)

    assert source_db.cleanup_accounting_records(cutoff=CUTOFF) == 0
    assert _outbox_ids(source_db) == {"kept-parent", "kept-child-a", "kept-child-b"}


def test_cleanup_never_deletes_pending_events(source_db: TokensUsageDB) -> None:
    source_db.accept_accounting_event(_charge("old-pending"))
    _set_state(source_db, "old-pending", projected_at=None)

    assert source_db.cleanup_accounting_records(cutoff=CUTOFF) == 0
    assert _outbox_ids(source_db) == {"old-pending"}


def test_cleanup_keeps_event_while_usage_row_exists(source_db: TokensUsageDB) -> None:
    source_db.accept_accounting_event(_charge("old-with-usage"))
    _set_state(source_db, "old-with-usage", drop_usage=False)

    assert source_db.cleanup_accounting_records(cutoff=CUTOFF) == 0
    assert _outbox_ids(source_db) == {"old-with-usage"}


def test_cleanup_requires_projected_at_before_cutoff(source_db: TokensUsageDB) -> None:
    source_db.accept_accounting_event(_charge("late-projection"))
    _set_state(source_db, "late-projection", projected_at=RECENT)

    assert source_db.cleanup_accounting_records(cutoff=CUTOFF) == 0
    assert _outbox_ids(source_db) == {"late-projection"}


def test_cleanup_deletes_unrolled_child_without_parent(source_db: TokensUsageDB) -> None:
    source_db.accept_accounting_event(_charge("unrolled-child", parent_event_id="missing-parent"))
    _set_state(source_db, "unrolled-child")

    assert source_db.cleanup_accounting_records(cutoff=CUTOFF) == 1
    assert _outbox_ids(source_db) == set()


def test_cleanup_processes_multiple_batches(source_db: TokensUsageDB) -> None:
    for index in range(5):
        event_id = f"batch-event-{index}"
        source_db.accept_accounting_event(_charge(event_id))
        _set_state(source_db, event_id)

    assert source_db.cleanup_accounting_records(cutoff=CUTOFF, batch_size=2, max_batches=1) == 2
    assert source_db.cleanup_accounting_records(cutoff=CUTOFF, batch_size=2) == 3
    assert _outbox_ids(source_db) == set()


def test_cleanup_audit_after_retention_is_clean(source_db: TokensUsageDB) -> None:
    _accept_family(source_db, "old-parent", ("old-child",))
    _set_state(source_db, "old-parent")
    _set_state(source_db, "old-child")
    _accept_family(source_db, "live-parent", ("live-child",))

    assert source_db.cleanup_accounting_records(cutoff=CUTOFF) == 2

    rows = source_db.list_accounting_source_audit_rows(limit=10)
    assert [row.event_id for row in rows] == ["live-child", "live-parent"]
    assert all(row.parent_link_state is not AccountingParentLinkState.UNROLLED for row in rows)


def test_existing_accounting_event_ids_chunks_large_input(source_db: TokensUsageDB) -> None:
    source_db.accept_accounting_event(_charge("present-early"))
    source_db.accept_accounting_event(_charge("present-late"))
    event_ids = (
        "present-early",
        *(f"missing-{index:04d}" for index in range(600)),
        "present-late",
    )

    assert source_db.existing_accounting_event_ids(event_ids) == frozenset(
        {"present-early", "present-late"}
    )
