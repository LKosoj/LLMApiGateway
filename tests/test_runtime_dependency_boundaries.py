from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import tests.runtime_boundary_subprocess as subprocess_support
import tests.runtime_dependency_boundary as boundary
from tests.runtime_boundary_subprocess import assert_fresh_import_order
from tests.runtime_dependency_boundary import (
    BoundaryViolation,
    analyze_db_http_imports_source,
    analyze_runtime_dependency_source,
    find_db_http_import_violations,
    find_runtime_dependency_boundary_violations,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _violations(source: str) -> tuple[BoundaryViolation, ...]:
    return analyze_runtime_dependency_source(
        textwrap.dedent(source).lstrip("\n"),
        filename="mutation.py",
    )


@pytest.mark.parametrize(
    "root, field",
    [
        pytest.param("app", "active_requests_registry", id="app-active-requests"),
        pytest.param("app", "rejections_db", id="app-rejections"),
        pytest.param(
            "request.app",
            "active_requests_registry",
            id="request-app-active-requests",
        ),
        pytest.param("request.app", "rejections_db", id="request-app-rejections"),
    ],
)
def test_direct_denied_state_reads_are_reported(root: str, field: str) -> None:
    assert _violations(f"value = {root}.state.{field}\n") == (BoundaryViolation("mutation.py", 1, 8, field),)


@pytest.mark.parametrize(
    "statement, expected_column",
    [
        pytest.param("app.state.rejections_db = value", 0, id="write"),
        pytest.param("del request.app.state.active_requests_registry", 4, id="delete"),
    ],
)
def test_denied_state_writes_and_deletes_are_reported(
    statement: str,
    expected_column: int,
) -> None:
    violation = _violations(statement + "\n")
    assert len(violation) == 1
    assert violation[0].column == expected_column
    assert violation[0].field in boundary.DENIED_STATE_FIELDS


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("services = app.state.services", id="app-services"),
        pytest.param("services = request.app.state.services", id="request-app-services"),
        pytest.param("request.state.request_id = 'request-1'", id="request-metadata-write"),
        pytest.param("value = request.state.route_name", id="request-metadata-read"),
    ],
)
def test_canonical_services_and_request_metadata_are_allowed(source: str) -> None:
    assert _violations(source + "\n") == ()


def test_results_are_stable_sorted_and_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "second = app.state.rejections_db\nfirst = app.state.active_requests_registry\n"
    original_walk = ast.walk

    def duplicate_walk(tree: ast.AST) -> list[ast.AST]:
        nodes = list(original_walk(tree))
        return nodes + nodes

    monkeypatch.setattr(boundary.ast, "walk", duplicate_walk)

    assert _violations(source) == (
        BoundaryViolation("mutation.py", 1, 9, "rejections_db"),
        BoundaryViolation("mutation.py", 2, 8, "active_requests_registry"),
    )


def test_current_foundational_targets_have_zero_violations() -> None:
    assert find_runtime_dependency_boundary_violations(REPO_ROOT) == ()


@pytest.mark.parametrize(
    "first, second",
    [
        (
            "llm_gateway_core.services.runtime_config",
            "llm_gateway_core.services.active_requests",
        ),
        (
            "llm_gateway_core.services.active_requests",
            "llm_gateway_core.services.runtime_config",
        ),
        (
            "llm_gateway_core.services.runtime_config",
            "llm_gateway_core.db.rejections_db",
        ),
        (
            "llm_gateway_core.db.rejections_db",
            "llm_gateway_core.services.runtime_config",
        ),
        (
            "llm_gateway_core.services.runtime_config",
            "llm_gateway_core.services.rejection_audit",
        ),
        (
            "llm_gateway_core.services.rejection_audit",
            "llm_gateway_core.services.runtime_config",
        ),
    ],
)
def test_foundational_import_orders_are_fresh_and_hermetic(
    first: str,
    second: str,
) -> None:
    assert_fresh_import_order(REPO_ROOT, first, second)


def test_import_probe_is_isolated_and_rejects_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completed = subprocess.CompletedProcess(
        args=["python"],
        returncode=0,
        stdout="",
        stderr="Exception ignored in: unraisable\n",
    )
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((args, kwargs))
        return completed

    monkeypatch.setattr(subprocess_support.subprocess, "run", fake_run)

    with pytest.raises(AssertionError, match="unraisable"):
        assert_fresh_import_order(REPO_ROOT, "first", "second", timeout=7)

    command = calls[0][0][0]
    assert isinstance(command, list)
    assert "-I" in command
    assert calls[0][1]["env"] == {}
    assert calls[0][1]["timeout"] == 7


def _http_import_violations(source: str) -> tuple[BoundaryViolation, ...]:
    return analyze_db_http_imports_source(textwrap.dedent(source).lstrip("\n"), filename="mutation.py")


@pytest.mark.parametrize(
    "source, field",
    [
        pytest.param("from fastapi import Request", "fastapi", id="from-fastapi"),
        pytest.param("import fastapi.responses", "fastapi.responses", id="import-fastapi-submodule"),
        pytest.param("import starlette.requests", "starlette.requests", id="import-starlette"),
        pytest.param("from starlette.datastructures import URL", "starlette.datastructures", id="from-starlette"),
        pytest.param(
            "from ..utils.client_ip import get_client_ip", "utils.client_ip", id="client-ip-helper"
        ),
        pytest.param("from ..utils import client_ip", "utils.client_ip", id="client-ip-module"),
        pytest.param(
            "from ..utils.usage_tracking import extract_request_x_title",
            "utils.usage_tracking.extract_request_x_title",
            id="request-extractor",
        ),
        pytest.param(
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from fastapi import Request",
            "fastapi",
            id="type-checking-block",
        ),
        pytest.param("def f():\n    import starlette\n", "starlette", id="function-local"),
    ],
)
def test_db_http_import_analyzer_reports_http_layer_imports(source: str, field: str) -> None:
    violations = _http_import_violations(source)
    assert [violation.field for violation in violations] == [field]


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("from ..utils.usage_tracking import FALLBACK_USAGE_SOURCE", id="usage-constant"),
        pytest.param("import aiosqlite", id="aiosqlite"),
        pytest.param("from .write_batcher import WriteBatcher", id="sibling"),
        pytest.param("import fastapi_extra", id="similar-prefix"),
    ],
)
def test_db_http_import_analyzer_allows_non_http_imports(source: str) -> None:
    assert _http_import_violations(source) == ()


def test_db_package_has_no_direct_http_imports() -> None:
    assert find_db_http_import_violations(REPO_ROOT) == ()


def test_rejections_db_does_not_load_http_framework_transitively() -> None:
    script = (
        "import sys\n"
        # Reuse the parent's import path so third-party deps (aiosqlite) resolve
        # even when they come from PYTHONPATH, which ``-I`` ignores.
        f"sys.path[:0] = {[str(REPO_ROOT), *sys.path]!r}\n"
        "import llm_gateway_core.db.rejections_db\n"
        "loaded = sorted(name for name in sys.modules if name.split('.', 1)[0] in ('fastapi', 'starlette'))\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=REPO_ROOT,
        env={},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
