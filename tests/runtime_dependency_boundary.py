"""Small regression gate for forbidden individual ``app.state`` fields."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


DENIED_STATE_FIELDS = frozenset({"active_requests_registry", "rejections_db"})
RUNTIME_DEPENDENCY_TARGETS = (
    Path("llm_gateway_core/services/active_requests.py"),
    Path("llm_gateway_core/db/rejections_db.py"),
    Path("llm_gateway_core/services/rejection_audit.py"),
)
DB_PACKAGE = Path("llm_gateway_core/db")
HTTP_FRAMEWORK_ROOTS = frozenset({"fastapi", "starlette"})


@dataclass(frozen=True, order=True)
class BoundaryViolation:
    path: str
    line: int
    column: int
    field: str


def analyze_runtime_dependency_source(
    source: str,
    *,
    filename: str,
) -> tuple[BoundaryViolation, ...]:
    """Find direct reads, writes, or deletes of denied ``*.state`` fields."""
    tree = ast.parse(source, filename=filename)
    violations = {
        BoundaryViolation(
            path=filename,
            line=node.lineno,
            column=node.col_offset,
            field=node.attr,
        )
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr in DENIED_STATE_FIELDS
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "state"
    }
    return tuple(sorted(violations))


def find_runtime_dependency_boundary_violations(
    repo_root: Path,
) -> tuple[BoundaryViolation, ...]:
    """Analyze the foundational modules guarded by this regression test."""
    violations: set[BoundaryViolation] = set()
    for relative_path in RUNTIME_DEPENDENCY_TARGETS:
        source = (repo_root / relative_path).read_text(encoding="utf-8")
        violations.update(analyze_runtime_dependency_source(source, filename=relative_path.as_posix()))
    return tuple(sorted(violations))


def _is_http_framework_module(module: str) -> bool:
    return module.split(".", 1)[0] in HTTP_FRAMEWORK_ROOTS


def _http_import_names(node: ast.AST) -> list[str]:
    """Return HTTP-layer names imported by an import node (empty if none)."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names if _is_http_framework_module(alias.name)]
    if not isinstance(node, ast.ImportFrom):
        return []
    module = node.module or ""
    if node.level == 0 and _is_http_framework_module(module):
        return [module]
    if module == "utils.client_ip" or module.endswith(".utils.client_ip"):
        return [module]
    if module == "utils" or module.endswith(".utils"):
        return [f"{module}.client_ip" for alias in node.names if alias.name == "client_ip"]
    if module == "utils.usage_tracking" or module.endswith(".utils.usage_tracking"):
        return [
            f"{module}.{alias.name}" for alias in node.names if alias.name.startswith("extract_request_")
        ]
    return []


def analyze_db_http_imports_source(
    source: str,
    *,
    filename: str,
) -> tuple[BoundaryViolation, ...]:
    """Find direct imports of the HTTP layer (fastapi/starlette, Request helpers).

    The whole tree is walked, so imports under ``if TYPE_CHECKING:`` or inside
    functions are reported as well.
    """
    tree = ast.parse(source, filename=filename)
    violations = {
        BoundaryViolation(path=filename, line=node.lineno, column=node.col_offset, field=name)
        for node in ast.walk(tree)
        for name in _http_import_names(node)
    }
    return tuple(sorted(violations))


def find_db_http_import_violations(repo_root: Path) -> tuple[BoundaryViolation, ...]:
    """Analyze every module of the db package for direct HTTP-layer imports."""
    violations: set[BoundaryViolation] = set()
    for path in sorted((repo_root / DB_PACKAGE).rglob("*.py")):
        relative_path = path.relative_to(repo_root).as_posix()
        violations.update(
            analyze_db_http_imports_source(path.read_text(encoding="utf-8"), filename=relative_path)
        )
    return tuple(sorted(violations))
