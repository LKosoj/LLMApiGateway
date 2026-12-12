"""Characterization tests for ``attempt_model_fallback_rule``.

They pin the observable sequence of one rule attempt -- fallback events with
their ``attempt_number``, the per-request attempt trail, upstream calls and
retry sleeps -- so the attempt engine can be restructured without changing it.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

from starlette.requests import Request

from llm_gateway_core.chat import attempt as attempt_module
from llm_gateway_core.chat.accounting import ChatTerminalHandoff
from llm_gateway_core.services.request_handler import RequestErrorDetail
from llm_gateway_core.services.upstream_routing_state import (
    SelectedUpstreamKey,
    UpstreamRoutingState,
)
from tests._async_compat import run_async

attempt_model_fallback_rule = attempt_module.attempt_model_fallback_rule

# Hook-injected collaborators: a bare load of any of these inside the attempt
# code would silently bypass the ``chat.entrypoints`` patch seam.
HOOK_NAMES = {"make_llm_request", "asyncio", "logging", "classify_error", "resolve_provider_auth_material"}
HOOK_GUARDED_DEFINITIONS = {"attempt_model_fallback_rule", "FallbackAttempt"}

SUCCESS = {
    "id": "chatcmpl-ok",
    "object": "chat.completion",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
}


def _make_request() -> Request:
    return Request({
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
        "query_string": b"",
        "state": {},
    })


def _provider(apikey: str = "KEY-A", models: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(baseUrl="https://prov.test/v1", apikey=apikey, type="openai", models=models or {})


def _err(text: str, status: int) -> RequestErrorDetail:
    return RequestErrorDetail(text, status_code=status)


class _RecordingRoutingState(UpstreamRoutingState):
    """Real routing state that also logs tracking calls into a shared journal."""

    def __init__(self, journal: list[tuple], forced_selection: SelectedUpstreamKey | None = None) -> None:
        super().__init__()
        self._journal = journal
        self._forced_selection = forced_selection

    def select_key_from_candidates(self, *args: Any, **kwargs: Any) -> SelectedUpstreamKey:
        if self._forced_selection is not None:
            return self._forced_selection
        return super().select_key_from_candidates(*args, **kwargs)

    def record_success(self, *args: Any, **kwargs: Any) -> None:
        self._journal.append(("track", True))
        return super().record_success(*args, **kwargs)

    def record_failure(self, *args: Any, **kwargs: Any) -> bool:
        self._journal.append(("track", False))
        return super().record_failure(*args, **kwargs)


@dataclass
class _Run:
    result: tuple
    events: list[tuple]
    journal: list[tuple]
    costs: list[float | None]
    attempts: list[dict]
    payloads: list[dict]
    auth_headers: list[str | None]
    sleeps: list[float]
    log: MagicMock = field(repr=False)


def _run(
    rule: dict,
    outcomes: list[tuple[object, object]],
    *,
    providers_config: dict | None = None,
    request_body: dict | None = None,
    attempt_number_start: int = 1,
    forced_selection: SelectedUpstreamKey | None = None,
    **kwargs: Any,
) -> _Run:
    request = _make_request()
    journal: list[tuple] = []
    events_db = Mock()
    events_db.insert_event.side_effect = lambda **kw: journal.append(("event", kw["attempt_number"], kw["success"]))
    payloads: list[dict] = []
    auth_headers: list[str | None] = []
    pending = list(outcomes)

    async def fake_make_llm_request(_client, _url, headers, payload, _stream, **_kw):
        payloads.append(dict(payload))
        auth_headers.append(headers.get("Authorization"))
        return pending.pop(0)

    async def fake_auth(_request, *, provider_name, provider_config, api_key):  # noqa: ARG001
        return SimpleNamespace(headers={"Authorization": f"Bearer {api_key}"}, upstream_key_fingerprint=None)

    sleep = AsyncMock()
    log = MagicMock()
    result = run_async(attempt_model_fallback_rule(
        request,
        object(),
        providers_config if providers_config is not None else {"prov": _provider()},
        "gw-model",
        request_body or {"model": "gw-model", "messages": [{"role": "user", "content": "hi"}]},
        {"provider": "prov", "model": "m1", **rule},
        False,
        proxy_http_clients={},
        upstream_routing_state=_RecordingRoutingState(journal, forced_selection),
        fallback_events_db=events_db,
        request_id="req-1",
        attempt_number_start=attempt_number_start,
        make_llm_request_hook=fake_make_llm_request,
        asyncio_hook=SimpleNamespace(sleep=sleep),
        logging_hook=log,
        classify_error_hook=lambda detail: "server_error" if getattr(detail, "status_code", None) == 500 else "other",
        resolve_provider_auth_material_hook=fake_auth,
        **kwargs,
    ))
    events = [
        (
            c.kwargs["attempt_number"],
            c.kwargs["success"],
            c.kwargs["error_type"],
            c.kwargs["upstream_key_fingerprint"],
        )
        for c in events_db.insert_event.call_args_list
    ]
    return _Run(
        result=result,
        events=events,
        journal=journal,
        costs=[c.kwargs["cost_usd"] for c in events_db.insert_event.call_args_list],
        attempts=list(getattr(request.state, "llmgateway_fallback_attempts", [])),
        payloads=payloads,
        auth_headers=auth_headers,
        sleeps=[c.args[0] for c in sleep.await_args_list],
        log=log,
    )


def test_retries_number_events_sequentially_and_sleep_between_attempts() -> None:
    run = _run(
        {"retry_count": 2, "retry_delay": 1},
        [(None, _err("boom", 500)), (None, _err("boom", 500)), (SUCCESS, None)],
        attempt_number_start=3,
    )
    response, error, next_attempt = run.result
    assert response == SUCCESS and error is None
    assert next_attempt == 6
    fp = run.events[0][3]
    assert run.events == [(3, False, "server_error", fp), (4, False, "server_error", fp), (5, True, None, fp)]
    assert len(run.payloads) == 3
    assert len(run.sleeps) == 2
    assert [(a["error_class"], a["http_status"]) for a in run.attempts] == [
        ("server_error", 500), ("server_error", 500), (None, None),
    ]


def test_subprovider_sweep_moves_to_next_subprovider_after_non_retryable_status() -> None:
    run = _run(
        {"retry_count": 1, "providers_order": ["a", "b"], "use_provider_order_as_fallback": True},
        [(None, _err("not found", 404)), (SUCCESS, None)],
    )
    assert run.result[0] == SUCCESS
    assert run.result[2] == 3
    assert [p["provider"] for p in run.payloads] == [
        {"order": ["a"], "allow_fallbacks": False}, {"order": ["b"], "allow_fallbacks": False},
    ]
    assert all("allow_fallbacks" not in p for p in run.payloads)
    assert [(e[0], e[1]) for e in run.events] == [(1, False), (2, True)]
    assert run.sleeps == []


def test_subprovider_sweep_with_only_non_retryable_failures_does_not_resweep() -> None:
    run = _run(
        {"retry_count": 2, "retry_delay": 1, "providers_order": ["a", "b"], "use_provider_order_as_fallback": True},
        [(None, _err("not found", 404)), (None, _err("not found", 404))],
    )
    response, error, next_attempt = run.result
    assert response is None
    assert error == "Model 'm1' failed from provider 'prov' and sub-provider b : not found"
    assert next_attempt == 3
    assert len(run.payloads) == 2
    assert run.sleeps == []
    assert [(e[0], e[1]) for e in run.events] == [(1, False), (2, False)]


def test_rate_limit_switches_key_without_spending_a_retry() -> None:
    run = _run(
        {"retry_count": 0},
        [(None, _err("Rate limit exceeded, please slow down", 429)), (SUCCESS, None)],
        providers_config={"prov": _provider("KEY-A,KEY-B")},
    )
    assert run.result[0] == SUCCESS
    assert run.result[2] == 3
    assert run.auth_headers == ["Bearer KEY-A", "Bearer KEY-B"]
    assert [(e[0], e[1]) for e in run.events] == [(1, False), (2, True)]
    assert run.events[0][3] != run.events[1][3]
    assert [a["upstream_key_fingerprint"] for a in run.attempts] == [run.events[0][3], run.events[1][3]]
    assert run.sleeps == []


def test_forced_tool_choice_downgrade_retries_once_without_spending_a_retry() -> None:
    body = {
        "model": "gw-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
        "tool_choice": "required",
    }
    run = _run(
        {"retry_count": 0},
        [(None, "tool_choice is not supported by this model"), (None, "tool_choice is not supported by this model")],
        request_body=body,
    )
    assert run.result[0] is None
    assert run.result[2] == 3
    assert [p["tool_choice"] for p in run.payloads] == ["required", "auto"]
    assert [(e[0], e[1]) for e in run.events] == [(1, False), (2, False)]
    assert run.sleeps == []


def test_chain_budget_equal_to_start_allows_exactly_one_call() -> None:
    run = _run(
        {"retry_count": 3, "retry_delay": 1},
        [(None, _err("boom", 500))],
        attempt_number_start=5,
        total_attempts_budget=5,
    )
    assert run.result == (None, "Model m1 failed with provider 'prov': boom", 6)
    assert len(run.payloads) == 1
    assert run.sleeps == []
    assert [(e[0], e[1]) for e in run.events] == [(5, False)]


def test_missing_provider_records_event_and_increments_attempt_number() -> None:
    run = _run({}, [], providers_config={}, attempt_number_start=2)
    assert run.result == (None, "Configured provider is unavailable for the requested model.", 3)
    assert run.events == [(2, False, "other", None)]
    assert run.payloads == []


def test_shared_concurrency_block_records_no_event_and_keeps_attempt_number() -> None:
    blocked = SelectedUpstreamKey(api_key=None, fingerprint="fp-x", blocked_reason="k1: shared key max concurrency reached")
    run = _run({}, [], attempt_number_start=4, forced_selection=blocked)
    assert run.result[0] is None
    assert run.result[2] == 4
    assert run.events == []
    assert run.payloads == []


def test_other_key_block_records_event_and_increments_attempt_number() -> None:
    blocked = SelectedUpstreamKey(api_key=None, fingerprint="fp-x", blocked_reason="k1: cooldown")
    run = _run({}, [], attempt_number_start=4, forced_selection=blocked)
    assert run.result[2] == 5
    assert run.events == [(4, False, "other", "fp-x")]


def test_responses_conversion_failure_records_attempt_and_event_without_upstream_call() -> None:
    provider = _provider(models={"m1": {"api_type": "responses"}})
    run = _run(
        {},
        [],
        providers_config={"prov": provider},
        request_body={"model": "gw-model", "messages": [{"role": "user", "content": "hi"}], "n": 2},
    )
    response, error, next_attempt = run.result
    assert response is None
    assert isinstance(error, RequestErrorDetail) and error.status_code == 400
    assert next_attempt == 2
    assert run.payloads == []
    assert [(e[0], e[1]) for e in run.events] == [(1, False)]
    assert [(a["provider"], a["http_status"]) for a in run.attempts] == [("prov", 400)]


def test_degenerate_response_returns_error_without_retry() -> None:
    run = _run({"retry_count": 2, "retry_delay": 1}, [({"choices": []}, None)])
    assert run.result == (
        None,
        "Model m1 failed with provider 'prov': Model response has no 'choices'.",
        2,
    )
    assert len(run.payloads) == 1
    assert run.sleeps == []


def test_degenerate_response_on_subprovider_stops_the_sweep() -> None:
    run = _run(
        {"retry_count": 2, "providers_order": ["a", "b"], "use_provider_order_as_fallback": True},
        [({"choices": []}, None)],
    )
    assert run.result == (
        None,
        "Model 'm1' failed from provider 'prov' and sub-provider a : Model response has no 'choices'.",
        2,
    )
    assert len(run.payloads) == 1


def test_success_tracks_before_event_and_failure_records_event_before_tracking() -> None:
    run = _run(
        {"retry_count": 1},
        [(None, _err("boom", 500)), (SUCCESS, None)],
    )
    assert run.result[0] == SUCCESS
    assert run.journal == [
        ("event", 1, False), ("track", False),
        ("track", True), ("event", 2, True),
    ]


def _bare_hook_loads(source: str, guarded: set[str]) -> list[str]:
    tree = ast.parse(source)
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or node.name not in guarded:
            continue
        seen.add(node.name)
        for inner in ast.walk(node):
            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load) and inner.id in HOOK_NAMES:
                found.append((inner.lineno, inner.id))
    report = [f"{lineno}: {name}" for lineno, name in sorted(found)]
    missing = guarded - seen
    if missing:
        report.append(f"missing definitions: {sorted(missing)}")
    return report


def test_attempt_code_reaches_collaborators_only_through_hooks() -> None:
    source = Path(attempt_module.__file__).read_text(encoding="utf-8")

    assert _bare_hook_loads(source, HOOK_GUARDED_DEFINITIONS) == []


def test_hook_guard_detects_bare_loads_and_missing_definitions() -> None:
    source = (
        "import logging\n"
        "class Attempt:\n"
        "    def run(self):\n"
        "        logging.info('x')\n"
        "        self._hooks.logging.info('ok')\n"
        "        return asyncio\n"
    )

    assert _bare_hook_loads(source, {"Attempt", "absent"}) == [
        "4: logging",
        "6: asyncio",
        "missing definitions: ['absent']",
    ]


_CAP_TEXT = "Invalid 'max_tokens': integer above maximum value. Expected a value <= 4096, but got 100000 instead."
_CAP_BODY = {"model": "gw-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100000}


def test_output_cap_clamp_retries_once_without_spending_a_retry() -> None:
    run = _run(
        {"retry_count": 0},
        [(None, _err(_CAP_TEXT, 400)), (SUCCESS, None)],
        request_body=_CAP_BODY,
    )
    assert run.result[0] == SUCCESS
    assert run.result[2] == 3
    assert [p["max_tokens"] for p in run.payloads] == [100000, 4096]
    assert [(e[0], e[1]) for e in run.events] == [(1, False), (2, True)]
    assert run.sleeps == []


def test_output_cap_clamp_applies_to_anthropic_max_tokens() -> None:
    anthropic = SimpleNamespace(baseUrl="https://prov.test/v1", apikey="KEY-A", type="anthropic", models={})
    text = (
        "max_tokens: 100000 > 64000, which is the maximum allowed number of output tokens "
        "for claude-sonnet-4-5-20250929"
    )
    run = _run(
        {"retry_count": 0},
        [(None, _err(text, 400)), (SUCCESS, None)],
        providers_config={"prov": anthropic},
        request_body=_CAP_BODY,
    )
    assert [p["max_tokens"] for p in run.payloads] == [100000, 64000]
    assert run.sleeps == []


def test_output_cap_clamp_applies_to_responses_max_output_tokens() -> None:
    responses = _provider(models={"m1": {"api_type": "responses"}})
    run = _run(
        {"retry_count": 0},
        [(None, _err(_CAP_TEXT, 400)), (SUCCESS, None)],
        providers_config={"prov": responses},
        request_body=_CAP_BODY,
    )
    assert [p["max_output_tokens"] for p in run.payloads] == [100000, 4096]
    assert run.sleeps == []


def test_thinking_budget_that_would_not_fit_under_the_cap_is_detected() -> None:
    conflicts = attempt_module.FallbackAttempt._thinking_budget_conflicts
    # Anthropic needs budget_tokens < max_tokens; the gateway never rewrites the budget.
    assert conflicts({"thinking": {"type": "enabled", "budget_tokens": 8000}}, 4096) == 8000
    assert conflicts({"thinking": {"type": "enabled", "budget_tokens": 4096}}, 4096) == 4096
    assert conflicts({"thinking": {"type": "enabled", "budget_tokens": 2000}}, 4096) is None
    assert conflicts({"thinking": {"type": "disabled"}}, 4096) is None
    assert conflicts({"max_tokens": 100}, 4096) is None


def test_retry_records_each_failure_cost_without_carrying_it_forward() -> None:
    first = _err("failure", 500)
    first.upstream_usage = {"cost": 0}
    second = _err("failure", 500)
    run = _run(
        {"retry_count": 1}, [(None, first), (None, second)],
        chat_accounting_handoff=ChatTerminalHandoff(), cost_rate_registry={},
    )
    assert run.costs == [0, None]
