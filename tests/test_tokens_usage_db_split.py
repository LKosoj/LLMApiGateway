from __future__ import annotations

import ast
from datetime import datetime, timedelta, UTC
from pathlib import Path

from llm_gateway_core.db import accounting_source_sql, tokens_usage_db, usage_analytics
from llm_gateway_core.db.tokens_usage_db import TokensUsageDB
from llm_gateway_core.db.usage_analytics import UsageAnalyticsMixin
from llm_gateway_core.services.accounting import (
    AccountingEvent,
    AccountingEventKind,
    AccountingUsage,
    BillingComponent,
    CostSource,
)

DB_DIR = Path(__file__).resolve().parents[1] / "llm_gateway_core" / "db"
SPLIT_MODULES = (DB_DIR / "accounting_source_sql.py", DB_DIR / "usage_analytics.py")

# Tests patch these names on tokens_usage_db; a patch only takes effect when the
# caller resolves the name through the facade's globals.
PATCHED_ON_FACADE = {
    "_open_accounting_source_connection",
    "_insert_accounting_usage",
    "_insert_accounting_outbox",
    "_insert_accounting_manifests",
    "_read_stored_accounting_event",
    "_read_accounting_audit_manifests",
    "_SQLITE_IN_CHUNK_SIZE",
    "_CLEANUP_BATCH_SIZE",
    "resolve_db_dir",
}


def test_split_modules_never_use_names_patched_on_facade() -> None:
    violations: list[str] = []
    for path in SPLIT_MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in PATCHED_ON_FACADE:
                violations.append(f"{path.name}:{node.lineno} uses {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in PATCHED_ON_FACADE:
                violations.append(f"{path.name}:{node.lineno} uses .{node.attr}")
            elif isinstance(node, ast.ImportFrom):
                imported = {alias.name for alias in node.names}
                if "tokens_usage_db" in (node.module or "") or "tokens_usage_db" in imported:
                    violations.append(f"{path.name}:{node.lineno} imports tokens_usage_db")
                for name in imported & PATCHED_ON_FACADE:
                    violations.append(f"{path.name}:{node.lineno} imports {name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "tokens_usage_db" in alias.name:
                        violations.append(f"{path.name}:{node.lineno} imports tokens_usage_db")
    assert violations == []


def test_facade_reexports_split_objects() -> None:
    for name in (
        "_open_accounting_source_connection",
        "_insert_accounting_usage",
        "_insert_accounting_outbox",
        "_read_stored_accounting_event",
        "_read_accounting_audit_manifests",
        "_SELECT_ACCOUNTING_SOURCE_AUDIT_PAGE_SQL",
    ):
        assert getattr(tokens_usage_db, name) is getattr(accounting_source_sql, name)
    for name in ("_escape_like", "_normalize_since_timestamp", "validate_usage_records_pagination"):
        assert getattr(tokens_usage_db, name) is getattr(usage_analytics, name)
    assert issubclass(TokensUsageDB, UsageAnalyticsMixin)
    assert "get_dashboard_usage" not in TokensUsageDB.__dict__


def _event(event_id: str, kind: AccountingEventKind, occurred_at: datetime, **extra) -> AccountingEvent:
    return AccountingEvent(
        version=1,
        event_id=event_id,
        kind=kind,
        api_key_id=1,
        method="POST",
        route_template="/v1/chat/completions",
        operation="chat",
        gateway_model="gw",
        provider="p1",
        model="m1",
        occurred_at=occurred_at,
        request_id=f"req-{event_id}",
        **extra,
    )


def test_rollup_child_validation_reads_chunk_size_patched_on_facade(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(tokens_usage_db, "resolve_db_dir", lambda _file: tmp_path)
    usage_db = TokensUsageDB(db_filename="usage.db")
    base_time = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    usage = AccountingUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=0.01)
    children = [
        _event(
            f"evt-child-{idx}",
            AccountingEventKind.CHARGE,
            base_time + timedelta(seconds=idx),
            usage=usage,
            cost_source=CostSource.COMPONENT_SUM,
            parent_event_id="evt-rollup",
            components=(
                BillingComponent(
                    provider="p1",
                    model="m1",
                    usage=usage,
                    cost_source=CostSource.TOKEN_REGISTRY,
                ),
            ),
        )
        for idx in range(3)
    ]
    rollup = _event(
        "evt-rollup",
        AccountingEventKind.ROLLUP,
        base_time + timedelta(seconds=10),
        usage=AccountingUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cost=0.0),
        cost_source=CostSource.RECEIPT_ROLLUP,
        child_event_ids=tuple(child.event_id for child in children),
        child_fingerprints=tuple(child.billing_fingerprint for child in children),
    )
    for child in children:
        usage_db.accept_accounting_event(child)

    statements: list[str] = []
    real_open = tokens_usage_db._open_accounting_source_connection

    def tracing_open(db_path):
        conn = real_open(db_path)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(tokens_usage_db, "_open_accounting_source_connection", tracing_open)
    monkeypatch.setattr(tokens_usage_db, "_SQLITE_IN_CHUNK_SIZE", 1)
    usage_db.accept_accounting_event(rollup)

    child_lookups = [
        sql for sql in statements if "SELECT event_id, billing_fingerprint, api_key_id, parent_event_id" in sql
    ]
    assert len(child_lookups) == 3
