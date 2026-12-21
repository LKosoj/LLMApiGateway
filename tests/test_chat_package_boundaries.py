"""Границы пакета движка чата `llm_gateway_core.chat`.

Храповик: модули вне `api/` не импортируют `llm_gateway_core.api.v1`. Список известных
нарушений сравнивается на точное равенство, поэтому он может только сжиматься.
"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = PROJECT_ROOT / "tests"
PACKAGE_ROOT = PROJECT_ROOT / "llm_gateway_core"
CHAT_PACKAGE = PACKAGE_ROOT / "chat"
API_V1 = "llm_gateway_core.api.v1"
CHAT_FACADE = "llm_gateway_core.api.v1.chat"
CHAT_FACADE_PATH = PACKAGE_ROOT / "api" / "v1" / "chat.py"
# Точки подмены движка живут в llm_gateway_core.chat.entrypoints; на фасаде их подменять нельзя.
ENTRYPOINT_SEAMS = {
    "make_llm_request",
    "asyncio",
    "logging",
    "classify_error",
    "resolve_provider_auth_material",
    "make_opencode_zen_request",
    "_attempt_model_fallback_rule",
    "_attempt_model_fallback_rule_impl",
    "_dispatch_chat_request",
    "_dispatch_chat_request_impl",
}
FACADE_TOP_LEVEL_FUNCTIONS = {
    "_read_json_request_body",
    "chat_completions",
    "openai_responses",
    "anthropic_messages",
    "anthropic_messages_count_tokens",
}
SCANNED_SUBPACKAGES = ("services", "db", "middleware", "agents", "utils", "config", "chat")

# Единственное исключение для chat/: ленивый импорт web-части Responses (web_* отложено).
KNOWN_CHAT_VIOLATIONS = {
    ("llm_gateway_core/chat/dialects.py", "llm_gateway_core.api.v1.responses_web_search"),
}

# (путь от корня проекта, импортируемый модуль). Номера строк намеренно не хранятся.
KNOWN_VIOLATIONS = KNOWN_CHAT_VIOLATIONS | {
    ("llm_gateway_core/services/router_model.py", "llm_gateway_core.api.v1.decisions"),
    ("llm_gateway_core/services/fusion_ensemble.py", "llm_gateway_core.api.v1.web"),
    ("llm_gateway_core/agents/web_research.py", "llm_gateway_core.api.v1.web_safe_fetch"),
}

# Модуль внутри chat/ → модули chat/, которые ему разрешено импортировать.
CHAT_DEPENDENCY_GRAPH: dict[str, set[str]] = {
    "__init__": set(),
    "sanitizers": set(),
    "model_behavior": {"sanitizers"},
    "dialects": set(),
    "accounting": set(),
    "responses_upstream": {"sanitizers"},
    "streaming": {"accounting", "dialects", "model_behavior", "sanitizers"},
    "key_routing": set(),
    "stream_observer": set(),
    "dispatch": {
        "accounting",
        "dialects",
        "key_routing",
        "model_behavior",
        "responses_upstream",
        "sanitizers",
        "streaming",
    },
    "attempt": {
        "accounting",
        "dialects",
        "dispatch",
        "key_routing",
        "model_behavior",
        "responses_upstream",
        "streaming",
    },
    "entrypoints": {"accounting", "attempt", "dispatch"},
}

FRESH_IMPORT_MODULES = (
    "llm_gateway_core.chat",
    *(
        f"llm_gateway_core.chat.{path.stem}"
        for path in sorted(CHAT_PACKAGE.glob("*.py"))
        if path.stem != "__init__"
    ),
    "llm_gateway_core.services.router_model",
    "llm_gateway_core.services.fusion_ensemble",
    "llm_gateway_core.services.runtime_config",
    "llm_gateway_core.middleware.chat_logging",
    "llm_gateway_core.services.translator_debug",
    "llm_gateway_core.services.web_engine_routing",
)

# Модули, которые при свежем импорте всё ещё тянут api.v1 (или падают на цикле через него).
KNOWN_IMPORT_LEAKS: set[str] = set()


def _module_package(path: Path) -> list[str]:
    return list(path.relative_to(PROJECT_ROOT).with_suffix("").parts[:-1])


def _imported_modules(source: str, package: list[str]) -> set[str]:
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                prefix = package[: len(package) - node.level + 1]
                module = ".".join(prefix + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            if module in {"llm_gateway_core.api", API_V1}:
                imported.update(f"{module}.{alias.name}" for alias in node.names)
            else:
                imported.add(module)
    return imported


def _is_api_v1(module: str) -> bool:
    return module == API_V1 or module.startswith(f"{API_V1}.")


def _scanned_files() -> list[Path]:
    files = sorted(PACKAGE_ROOT.glob("*.py"))
    for subpackage in SCANNED_SUBPACKAGES:
        files.extend(sorted((PACKAGE_ROOT / subpackage).rglob("*.py")))
    return [path for path in files if "__pycache__" not in path.parts]


def _api_v1_violations() -> set[tuple[str, str]]:
    violations: set[tuple[str, str]] = set()
    for path in _scanned_files():
        source = path.read_text(encoding="utf-8")
        for module in _imported_modules(source, _module_package(path)):
            if _is_api_v1(module):
                violations.add((path.relative_to(PROJECT_ROOT).as_posix(), module))
    return violations


def test_api_v1_imports_outside_api_only_shrink() -> None:
    violations = _api_v1_violations()

    assert violations - KNOWN_VIOLATIONS == set(), "новый импорт api.v1 вне api/"
    assert KNOWN_VIOLATIONS - violations == set(), "нарушение исчезло: удали его из KNOWN_VIOLATIONS"


def test_chat_package_never_imports_api_v1() -> None:
    chat_violations = {
        violation for violation in _api_v1_violations() if violation[0].startswith("llm_gateway_core/chat/")
    }

    assert chat_violations == KNOWN_CHAT_VIOLATIONS


def test_import_scanner_detects_a_lazy_relative_api_v1_import() -> None:
    source = "def run():\n    from ..api.v1.chat import x\n    from ..api import v1\n"
    package = ["llm_gateway_core", "services"]

    assert {module for module in _imported_modules(source, package) if _is_api_v1(module)} == {
        "llm_gateway_core.api.v1.chat",
        "llm_gateway_core.api.v1",
    }


def test_chat_package_init_is_empty() -> None:
    assert (CHAT_PACKAGE / "__init__.py").read_bytes() == b""


def test_chat_modules_form_the_declared_one_way_dependency_graph() -> None:
    modules = {path.stem for path in CHAT_PACKAGE.glob("*.py")}
    assert modules == set(CHAT_DEPENDENCY_GRAPH), "граф CHAT_DEPENDENCY_GRAPH не совпадает с файлами chat/"

    for module, allowed in CHAT_DEPENDENCY_GRAPH.items():
        path = CHAT_PACKAGE / f"{module}.py"
        chat_imports = {
            imported.removeprefix("llm_gateway_core.chat.")
            for imported in _imported_modules(path.read_text(encoding="utf-8"), _module_package(path))
            if imported.startswith("llm_gateway_core.chat.")
        }
        assert chat_imports <= allowed, f"{module} импортирует {sorted(chat_imports - allowed)}"
        assert "entrypoints" not in chat_imports


def _fresh_import_api_v1_modules(module: str) -> list[str] | None:
    script = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module!r})\n"
        f"print(json.dumps(sorted(m for m in sys.modules if m == {API_V1!r} or m.startswith({API_V1 + '.'!r}))))\n"
    )
    # Без -I и без пустого env: зависимости в этом окружении приходят через PYTHONPATH.
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    if completed.returncode != 0:
        return None
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("module", FRESH_IMPORT_MODULES)
def test_fresh_import_does_not_load_api_v1(module: str) -> None:
    loaded = _fresh_import_api_v1_modules(module)
    is_clean = loaded == []

    if module in KNOWN_IMPORT_LEAKS:
        assert not is_clean, f"{module} импортируется чисто: удали его из KNOWN_IMPORT_LEAKS"
    else:
        assert is_clean, f"{module} при свежем импорте тянет api.v1: {loaded}"


def _facade_seam_patches(source: str) -> list[str]:
    tree = ast.parse(source)
    facade_aliases = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "llm_gateway_core.api.v1"
        for alias in node.names
        if alias.name == "chat"
    } | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == CHAT_FACADE and alias.asname
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for seam in ENTRYPOINT_SEAMS:
                if node.value == f"{CHAT_FACADE}.{seam}" or node.value.startswith(f"{CHAT_FACADE}.{seam}."):
                    found.append(f"{node.lineno}: {node.value}")
        elif (
            isinstance(node, ast.Call)
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in facade_aliases
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in ENTRYPOINT_SEAMS
        ):
            found.append(f"{node.lineno}: {node.args[0].id}.{node.args[1].value}")
    return sorted(found)


def test_tests_never_patch_engine_seams_on_the_chat_facade() -> None:
    violations = {
        path.relative_to(PROJECT_ROOT).as_posix(): found
        for path in sorted(TESTS_ROOT.rglob("*.py"))
        if "__pycache__" not in path.parts
        and path.name != Path(__file__).name
        and (found := _facade_seam_patches(path.read_text(encoding="utf-8")))
    }

    assert violations == {}


def test_facade_seam_guard_detects_string_and_object_patches() -> None:
    source = (
        "from llm_gateway_core.api.v1 import chat as chat_api\n"
        "patch('llm_gateway_core.api.v1.chat.make_llm_request')\n"
        "patch.object(chat_api, 'logging')\n"
        "patch('llm_gateway_core.api.v1.chat.settings')\n"
    )

    assert _facade_seam_patches(source) == [
        "2: llm_gateway_core.api.v1.chat.make_llm_request",
        "3: chat_api.logging",
    ]


def test_chat_facade_only_defines_endpoints_and_body_reader() -> None:
    tree = ast.parse(CHAT_FACADE_PATH.read_text(encoding="utf-8"))
    functions = {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    imported = {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }

    assert functions == FACADE_TOP_LEVEL_FUNCTIONS
    assert imported & (ENTRYPOINT_SEAMS - {"logging"}) == set()
