"""Entity cards for the master UI: one provider or one gateway model on a page.

``GET /v1/admin/providers/{name}/card`` and ``GET /v1/admin/models/{name}/card``
gather what is otherwise spread over the Live, Failures and Topology pages.
Everything is read-only except the two actions at the bottom (close a provider
breaker, lift a key cooldown). Provider keys appear only as fingerprints.

The route preview of a model card re-uses ``model_selection_strategy`` without
side effects: no exploration, no random pick, no routing-state writes.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import combinations
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from llm_gateway_core.api.v1.stats import (
    HTML_DIR,
    _capture_app_services,
    _capture_runtime_snapshot,
    _is_master_caller,
    _resolve_analytics_window,
)
from llm_gateway_core.config.loader import resolve_provider_api_key_value
from llm_gateway_core.services.model_selection_strategy import (
    StrategyPriceMissingError,
    _p2c_wins,
    order_by_strategy,
)
from llm_gateway_core.services.upstream_latency_stats import SUCCESS_RATE_FLOOR
from llm_gateway_core.services.upstream_routing_state import (
    LEAST_USED_WINDOW_SECONDS,
    CircuitBreakerSettings,
    fingerprint_api_key,
    upstream_limits_for_model,
)
from llm_gateway_core.utils.api_keys import split_api_keys
from llm_gateway_core.utils.provider_error_redaction import redact_provider_error_text
from llm_gateway_core.utils.html_cache import get_template

if TYPE_CHECKING:
    from llm_gateway_core.config.loader import ConfigLoader

logger = logging.getLogger(__name__)

router = APIRouter()

# The cheapest strategy needs a request size; the card ranks for this one.
PREVIEW_PROMPT_TOKENS = 1000
_CIRCUIT_STATE_FIELDS = ("circuit_state", "circuit_open_remaining_seconds", "circuit_recent_failures")
_OPERATION_ROUTE_KEY = "routes"


def _require_master(request: Request) -> None:
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Entity cards are available only to the master API key.")


def _dump(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    return dict(value) if isinstance(value, Mapping) else None


def _safe_base_url(url: Any) -> str | None:
    """The URL without credentials, query and fragment."""
    if not isinstance(url, str) or not url:
        return None
    parts = urlsplit(url)
    host = parts.hostname or ""
    try:
        port = parts.port
    except ValueError:
        port = None
    if ":" in host:  # IPv6-адрес надо вернуть в квадратных скобках
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port else host
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _provider_config_or_404(config_loader: "ConfigLoader", name: str) -> Any:
    provider_config = (config_loader.providers_config or {}).get(name)
    if provider_config is None:
        raise HTTPException(status_code=404, detail=f"Provider '{name}' is not configured.")
    return provider_config


def _breaker_settings(provider_config: Any) -> CircuitBreakerSettings | None:
    return CircuitBreakerSettings.from_config(getattr(provider_config, "circuit_breaker", None))


def _provider_keys(provider_config: Any) -> list[dict[str, Any]]:
    """Keys of a provider as fingerprints; the base key first, then pool keys."""
    keys: list[dict[str, Any]] = []
    base = split_api_keys(resolve_provider_api_key_value(getattr(provider_config, "apikey", None)))
    for key in base:
        keys.append({"fingerprint": fingerprint_api_key(key), "pool": None, "id": None, "enabled": True, "priority": None})
    pools = getattr(provider_config, "upstream_key_pools", None) or {}
    for pool_name, pool in pools.items():
        for spec in pool.keys:
            for key in split_api_keys(resolve_provider_api_key_value(spec.apikey)):
                keys.append(
                    {
                        "fingerprint": fingerprint_api_key(key),
                        "pool": pool_name,
                        "id": spec.id,
                        "enabled": bool(spec.enabled),
                        "priority": spec.priority,
                    }
                )
    if not keys:
        keys.append({"fingerprint": fingerprint_api_key(None), "pool": None, "id": None, "enabled": True, "priority": None})
    return keys


def _provider_config_summary(provider_config: Any) -> dict[str, Any]:
    pools = getattr(provider_config, "upstream_key_pools", None) or {}
    routing = getattr(provider_config, "routing", None)
    subscription_quota = getattr(provider_config, "subscription_quota", None)
    headers = getattr(provider_config, "custom_headers", None) or {}
    return {
        "base_url": _safe_base_url(getattr(provider_config, "baseUrl", None)),
        "type": getattr(provider_config, "type", None),
        "proxy_configured": bool(getattr(provider_config, "proxy", None)),
        "cost_currency": getattr(provider_config, "usage_cost_currency", None),
        "routing": _dump(routing),
        "upstream_limits": _dump(getattr(provider_config, "upstream_limits", None)),
        "circuit_breaker": _dump(getattr(provider_config, "circuit_breaker", None)),
        "custom_header_names": sorted(str(name) for name in headers),
        "switch_on_leading_ideograph": getattr(provider_config, "switch_on_leading_ideograph", None),
        "prompt_cache": getattr(provider_config, "prompt_cache", None),
        "subscription_quota_kind": getattr(subscription_quota, "kind", None),
        "key_pools": {
            name: {"strategy": getattr(pool, "strategy", None), "keys": len(pool.keys)}
            for name, pool in pools.items()
        },
    }


# ── where a provider / model is used ──────────────────────────────────────────

def _fallback_members(rule: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    members = [("target", fm) for fm in rule.get("fallback_models") or [] if isinstance(fm, Mapping)]
    overflow = rule.get("context_overflow_fallback")
    if isinstance(overflow, Mapping) and overflow.get("provider"):
        members.append(("context_overflow", overflow))
    return members


def _fusion_members(rule: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    members = [("panel", m) for m in rule.get("panel") or [] if isinstance(m, Mapping)]
    for role in ("main_model", "judge_model"):
        member = rule.get(role)
        if isinstance(member, Mapping):
            members.append((role, member))
    members.extend(("reserve", m) for m in rule.get("reserve") or [] if isinstance(m, Mapping))
    return members


def _operation_members(rule: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    return [("route", r) for r in rule.get(_OPERATION_ROUTE_KEY) or [] if isinstance(r, Mapping)]


def _iter_rules(config_loader: "ConfigLoader"):
    """``(kind, section, gateway_model, rule, members)`` for every rule that names providers."""
    for name, rule in (config_loader.fallback_rules or {}).items():
        if isinstance(rule, Mapping):
            yield "fallback", None, name, rule, _fallback_members(rule)
    for name, rule in (getattr(config_loader, "fusion_rules", None) or {}).items():
        if isinstance(rule, Mapping):
            yield "fusion", None, name, rule, _fusion_members(rule)
    for section, rules in (getattr(config_loader, "operation_rules", None) or {}).items():
        if not isinstance(rules, Mapping):
            continue
        for name, rule in rules.items():
            if isinstance(rule, Mapping):
                yield "operation", section, name, rule, _operation_members(rule)


def _provider_used_in(config_loader: "ConfigLoader", provider: str) -> list[dict[str, Any]]:
    used: list[dict[str, Any]] = []
    for kind, section, gateway_model, _rule, members in _iter_rules(config_loader):
        for position, (role, member) in enumerate(members, start=1):
            if member.get("provider") != provider:
                continue
            used.append(
                {
                    "kind": kind,
                    "section": section,
                    "gateway_model": gateway_model,
                    "role": role,
                    "position": position,
                    "model": member.get("model"),
                }
            )
    return used


# ── period aggregates ─────────────────────────────────────────────────────────

_USAGE_FIELDS = (
    "requests", "prompt_tokens", "completion_tokens", "total_tokens", "cost",
    "avg_duration_ms", "max_duration_ms", "duration_p95_ms", "ttft_avg_ms", "tokens_per_second",
)


async def _period_aggregates(request: Request, range_name: str, **filters: str) -> dict[str, Any]:
    services = _capture_app_services(request)
    start, end, bucket = _resolve_analytics_window(range_name, None)
    usage = await services.tokens_usage_db.get_dashboard_usage_summary(start, end, **filters)
    fallback = await services.fallback_events_db.get_dashboard_fallback(bucket, start, end, **filters)
    return {
        "range": range_name,
        "usage": {field: usage.get(field) for field in _USAGE_FIELDS},
        "attempts": fallback["summary"],
        "requests": fallback["requests"],
        "error_types": fallback["error_types"][:10],
        "upstream": fallback["upstream"],
    }


# ── per-target state ──────────────────────────────────────────────────────────

def _price_of(request: Request, provider: str, model: str) -> dict[str, Any] | None:
    rates = _capture_runtime_snapshot(request).cost_rate_registry.get((provider, model))
    if rates is None:
        return None
    return {
        "input_rate": rates.input_rate,
        "output_rate": rates.output_rate,
        "cached_input_rate": rates.cached_input_rate,
    }


def _is_cost_free(provider_config: Any, model: str) -> bool:
    models = getattr(provider_config, "models", None)
    metadata = models.get(model) if isinstance(models, Mapping) else None
    return isinstance(metadata, Mapping) and metadata.get("runtime_cost_free") is True


def _strip_circuit(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in _CIRCUIT_STATE_FIELDS}


def _redacted_error(value: Any) -> str | None:
    """Upstream sometimes echoes a key prefix in its error; show only the redacted text."""
    if not value:
        return None
    return redact_provider_error_text(value)


def _key_state(
    row: Mapping[str, Any] | None,
    fingerprint: str,
    pause: Mapping[str, Any] | None,
    quota_blocked: bool,
) -> dict[str, Any]:
    reasons: list[str] = []
    cooldown = float((row or {}).get("cooldown_remaining_seconds") or 0.0)
    if cooldown > 0:
        reasons.append("cooldown")
    if pause is not None:
        reasons.append("paused")
    if quota_blocked:
        reasons.append("quota_exhausted")
    state: dict[str, Any] = {
        "fingerprint": fingerprint,
        "health_status": (row or {}).get("health_status", "unknown"),
        "cooldown_remaining_seconds": cooldown,
        "cooldown_escalation_level": (row or {}).get("cooldown_escalation_level", 0),
        "last_error": _redacted_error((row or {}).get("last_error")),
        "last_checked_at": (row or {}).get("last_checked_at"),
        "penalty_score": (row or {}).get("penalty_score", 0.0),
        "requests_last_minute": (row or {}).get("requests_last_minute", 0),
        "requests_last_day": (row or {}).get("requests_last_day", 0),
        "tokens_last_day": (row or {}).get("tokens_last_day", 0),
        "observed_limits": (row or {}).get("observed_limits", {}),
        "paused": (
            {"reason": pause["reason"], "remaining_seconds": pause["remaining_seconds"]}
            if pause is not None
            else None
        ),
        "blocked_reasons": reasons,
    }
    return state


class _CardContext:
    """Router state read once per card, so every target sees the same moment."""

    def __init__(self, request: Request) -> None:
        services = _capture_app_services(request)
        snapshot = _capture_runtime_snapshot(request)
        self.request = request
        self.config_loader = snapshot.config_loader
        self.providers_config: Mapping[str, Any] = self.config_loader.providers_config or {}
        self.routing_state = services.upstream_routing_state
        self.latency_stats = services.upstream_latency_stats
        self.rows = {
            (row["provider"], row["model"], row["upstream_key_fingerprint"]): row
            for row in self.routing_state.get_status_rows()
        }
        self.pauses = self.routing_state.get_manual_pauses()
        self.latency = {(row["provider"], row["model"]): row for row in self.latency_stats.snapshot()}

    def pause_for(self, provider: str, fingerprint: str, model: str) -> Mapping[str, Any] | None:
        for pause in self.pauses:
            if pause["provider"] == provider and pause["upstream_key_fingerprint"] == fingerprint:
                if pause["model"] in (None, model):
                    return pause
        return None

    def breaker(self, provider: str) -> dict[str, Any] | None:
        settings = _breaker_settings(self.providers_config.get(provider))
        snapshot = self.routing_state.circuit_breaker_snapshot(provider, settings)
        if snapshot is not None and "last_failure" in snapshot:
            snapshot = {**snapshot, "last_failure": _redacted_error(snapshot["last_failure"])}
        return snapshot

    def key_states(self, provider: str, model: str, fingerprints: list[str]) -> list[dict[str, Any]]:
        return [
            _key_state(
                self.rows.get((provider, model, fingerprint)),
                fingerprint,
                self.pause_for(provider, fingerprint, model),
                self.routing_state.has_zero_remaining_quota_block(provider, model, fingerprint),
            )
            for fingerprint in fingerprints
        ]

    def target_state(self, role: str, position: int, member: Mapping[str, Any], requests_last_hour: int) -> dict[str, Any]:
        provider, model = member.get("provider"), member.get("model")
        provider_config = self.providers_config.get(provider)
        configured = provider_config is not None
        fingerprints = (
            self.routing_state.key_fingerprints_for_rule(provider_config, member) if configured else []
        )
        keys = self.key_states(provider, model, fingerprints)
        breaker = self.breaker(provider) if configured else None
        reasons: list[str] = []
        if not configured:
            reasons.append("provider_not_configured")
        if breaker is not None and breaker["state"] == "open":
            reasons.append("circuit_open")
        if configured and keys and all(key["blocked_reasons"] for key in keys):
            for key in keys:
                reasons.extend(key["blocked_reasons"])
        penalties = [float(key["penalty_score"] or 0.0) for key in keys]
        return {
            "role": role,
            "position": position,
            "provider": provider,
            "model": model,
            "upstream_key_pool": member.get("upstream_key_pool"),
            "retry_count": member.get("retry_count"),
            "retry_delay": member.get("retry_delay"),
            "configured": configured,
            "available": not reasons,
            "unavailable_reasons": sorted(set(reasons)),
            "keys": keys,
            "penalty_score": min(penalties) if penalties else 0.0,
            "circuit_breaker": breaker,
            "latency": self.latency.get((provider, model)),
            "price": _price_of(self.request, provider, model),
            "runtime_cost_free": _is_cost_free(provider_config, model) if configured else False,
            "requests_last_hour": requests_last_hour,
            "learned_output_token_cap": self.routing_state.output_token_cap(provider, model),
            "forced_tool_choice_unsupported": self.routing_state.forced_tool_choice_unsupported(provider, model),
        }


# ── route preview ─────────────────────────────────────────────────────────────

class _FrozenLatencyStats:
    """Latency stats as the strategy sees them, but never exploring and never random."""

    def __init__(self, stats: Any) -> None:
        self._stats = stats

    def estimate(self, provider: str, model: str, *, is_streaming: bool) -> float | None:
        return self._stats.estimate(provider, model, is_streaming=is_streaming)

    def should_explore(self) -> bool:
        return False


def _p2c_scores(context: _CardContext, targets: list[dict[str, Any]], *, is_streaming: bool) -> list[dict[str, Any]]:
    scores = []
    for target in targets:
        provider, model = target["provider"], target["model"]
        estimate = context.latency_stats.estimate(provider, model, is_streaming=is_streaming)
        rate = context.latency_stats.success_rate(provider, model)
        score = None if estimate is None else estimate / max(1.0 if rate is None else rate, SUCCESS_RATE_FLOOR)
        scores.append({"position": target["position"], "estimate": estimate, "success_rate": rate, "score": score})
    return scores


def _p2c_first_probabilities(
    context: _CardContext, targets: list[dict[str, Any]], *, is_streaming: bool
) -> dict[int, float]:
    """Chance of each target to be tried first: every pair is equally likely, the better of two wins."""
    candidates = []
    for target in targets:
        provider, model = target["provider"], target["model"]
        rate = context.latency_stats.success_rate(provider, model)
        candidates.append(
            (
                context.latency_stats.estimate(provider, model, is_streaming=is_streaming),
                1.0 if rate is None else rate,
            )
        )
    wins = dict.fromkeys(range(len(targets)), 0)
    pairs = list(combinations(range(len(targets)), 2))
    for first, second in pairs:
        wins[first if _p2c_wins(candidates[first], candidates[second]) else second] += 1
    total = len(pairs) or 1
    return {targets[index]["position"]: wins[index] / total for index in wins}


def _order_with_penalty(positions: list[int], targets_by_position: Mapping[int, dict[str, Any]]) -> list[int]:
    # dispatch re-sorts the strategy order by penalty; the sort is stable.
    return sorted(positions, key=lambda position: targets_by_position[position]["penalty_score"])


def _route_preview(
    context: _CardContext, rule: Mapping[str, Any], targets: list[dict[str, Any]]
) -> dict[str, Any]:
    strategy = rule.get("strategy") or "ordered"
    dynamic_penalty = bool(rule.get("dynamic_penalty"))
    preview: dict[str, Any] = {
        "strategy": strategy,
        "rotate_models": bool(rule.get("rotate_models")),
        "dynamic_penalty": dynamic_penalty,
        "assumed_prompt_tokens": PREVIEW_PROMPT_TOKENS if strategy == "cheapest" else None,
        "random": strategy == "p2c",
        "depends_on_client_key": strategy == "lkgp",
        "orders": [],
        "first_probabilities": None,
        "p2c_scores": None,
        "error": None,
    }
    if not targets:
        return preview
    by_position = {target["position"]: target for target in targets}
    chain = [fm for role, fm in _fallback_members(rule) if role == "target"]
    chain_targets = [by_position[index + 1] for index in range(len(chain))]
    rules = [{**fm, "_pos": index + 1} for index, fm in enumerate(chain)]
    all_positions = [index + 1 for index in range(len(chain))]

    def run(strategy_name: str, *, is_streaming: bool = False) -> list[int]:
        ordered = order_by_strategy(
            rules,
            strategy_name,
            is_streaming=is_streaming,
            latency_stats=_FrozenLatencyStats(context.latency_stats),  # type: ignore[arg-type]
            providers_config=context.providers_config,
            cost_rate_registry=_capture_runtime_snapshot(context.request).cost_rate_registry,
            request_body={},
            prompt_tokens=PREVIEW_PROMPT_TOKENS,
            routing_state=context.routing_state,
            memory_key=None,
        )
        return [item["_pos"] for item in ordered]

    labelled: list[tuple[str, list[int]]] = []
    try:
        if strategy == "fastest":
            labelled = [("streaming", run(strategy, is_streaming=True)), ("non_streaming", run(strategy))]
        elif strategy in ("cheapest", "least-used"):
            labelled = [("any", run(strategy))]
        elif strategy == "p2c":
            preview["first_probabilities"] = {
                "streaming": _p2c_first_probabilities(context, chain_targets, is_streaming=True),
                "non_streaming": _p2c_first_probabilities(context, chain_targets, is_streaming=False),
            }
            preview["p2c_scores"] = {
                "streaming": _p2c_scores(context, chain_targets, is_streaming=True),
                "non_streaming": _p2c_scores(context, chain_targets, is_streaming=False),
            }
        else:
            labelled = [("any", all_positions)]
    except StrategyPriceMissingError as exc:
        preview["error"] = {"code": "price_missing", "detail": str(exc)}
    for label, positions in labelled:
        if dynamic_penalty:
            positions = _order_with_penalty(positions, by_position)
        first_available = next((p for p in positions if by_position[p]["available"]), None)
        preview["orders"].append({"kind": label, "positions": positions, "first_available": first_available})
    return preview


# ── cards ─────────────────────────────────────────────────────────────────────

def _provider_models(
    context: _CardContext, name: str, provider_config: Any, used_in: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    declared = getattr(provider_config, "models", None)
    names: set[str] = set(declared) if isinstance(declared, Mapping) else set()
    names.update(getattr(provider_config, "available_models", None) or [])
    names.update(model for provider, model, _fp in context.rows if provider == name)
    names.update(model for provider, model in context.latency if provider == name)
    names.update(item["model"] for item in used_in if item.get("model"))
    models = []
    fingerprints = [key["fingerprint"] for key in _provider_keys(provider_config)]
    for model in sorted(names):
        limits = upstream_limits_for_model(provider_config, model)
        models.append(
            {
                "model": model,
                "configured_limits": {k: v for k, v in asdict(limits).items() if v is not None} if limits else None,
                "price": _price_of(context.request, name, model),
                "runtime_cost_free": _is_cost_free(provider_config, model),
                "keys": context.key_states(name, model, fingerprints),
                "latency": context.latency.get((name, model)),
                "learned_output_token_cap": context.routing_state.output_token_cap(name, model),
                "forced_tool_choice_unsupported": context.routing_state.forced_tool_choice_unsupported(name, model),
                "used_in": [item for item in used_in if item.get("model") == model],
            }
        )
    return models


@router.get("/admin/providers/{name}/card", response_class=JSONResponse, tags=["Entity Cards"])
async def get_provider_card(request: Request, name: str, range_name: str = Query("24h", alias="range")):
    _require_master(request)
    context = _CardContext(request)
    provider_config = _provider_config_or_404(context.config_loader, name)
    used_in = _provider_used_in(context.config_loader, name)
    keys = _provider_keys(provider_config)
    key_rows = [
        _strip_circuit(row) for (provider, _model, _fp), row in context.rows.items() if provider == name
    ]
    card = {
        "provider": name,
        "generated_at": datetime.now(UTC).isoformat(),
        "config": _provider_config_summary(provider_config),
        "keys": keys,
        "circuit_breaker": context.breaker(name),
        "models": _provider_models(context, name, provider_config, used_in),
        "unavailable_targets": [
            {"model": row["model"], "fingerprint": row["upstream_key_fingerprint"],
             "cooldown_remaining_seconds": row["cooldown_remaining_seconds"], "health_status": row["health_status"]}
            for row in key_rows
            if row["cooldown_remaining_seconds"] > 0
        ],
        "pauses": [pause for pause in context.pauses if pause["provider"] == name],
        "used_in": used_in,
        "period": await _period_aggregates(request, range_name, provider=name),
    }
    return JSONResponse(content=card)


def _find_gateway_model(config_loader: "ConfigLoader", name: str):
    for kind, section, gateway_model, rule, members in _iter_rules(config_loader):
        if gateway_model == name:
            return kind, section, rule, members
    for gateway_model, rule in (getattr(config_loader, "router_rules", None) or {}).items():
        if gateway_model == name and isinstance(rule, Mapping):
            return "router", None, rule, []
    return None


@router.get("/admin/models/{gateway_model:path}/card", response_class=JSONResponse, tags=["Entity Cards"])
async def get_model_card(request: Request, gateway_model: str, range_name: str = Query("24h", alias="range")):
    _require_master(request)
    context = _CardContext(request)
    found = _find_gateway_model(context.config_loader, gateway_model)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Gateway model '{gateway_model}' is not configured.")
    kind, section, rule, members = found
    pairs = [(m.get("provider"), m.get("model")) for _role, m in members]
    counts = context.routing_state.request_counts(pairs, LEAST_USED_WINDOW_SECONDS)
    targets = [
        context.target_state(role, position, member, counts.get((member.get("provider"), member.get("model")), 0))
        for position, (role, member) in enumerate(members, start=1)
    ]
    router_targets = rule.get("targets") if kind == "router" else None
    card = {
        "gateway_model": gateway_model,
        "kind": kind,
        "section": section,
        "generated_at": datetime.now(UTC).isoformat(),
        "settings": {
            key: rule.get(key)
            for key in (
                "strategy", "rotate_models", "dynamic_penalty", "max_total_attempts", "strip_think_tags",
                "compress_tool_results", "tool_call_rescue", "validate_response_schema",
                "selector_model", "include_details_default",
            )
            if key in rule
        },
        "targets": targets,
        "router_targets": router_targets,
        "route_preview": _route_preview(context, rule, targets) if kind == "fallback" else None,
        "period": await _period_aggregates(request, range_name, gateway_model=gateway_model),
    }
    return JSONResponse(content=card)


# ── actions ───────────────────────────────────────────────────────────────────

class CooldownClearRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provider: str = Field(min_length=1)
    key_fingerprint: str = Field(min_length=1)
    model: str | None = Field(default=None, min_length=1)


@router.post("/admin/providers/{name}/circuit/reset", tags=["Entity Cards"])
async def reset_provider_circuit(request: Request, name: str):
    _require_master(request)
    provider_config = _provider_config_or_404(_capture_runtime_snapshot(request).config_loader, name)
    settings = _breaker_settings(provider_config)
    if settings is None:
        raise HTTPException(status_code=404, detail=f"Provider '{name}' has no circuit_breaker block.")
    state = _capture_app_services(request).upstream_routing_state
    reset = state.reset_circuit(name)
    logger.info("Circuit breaker of provider '%s' reset by master (had state: %s).", name, reset)
    return {"provider": name, "reset": reset, "circuit_breaker": state.circuit_breaker_snapshot(name, settings)}


@router.post("/admin/upstream-cooldowns/clear", tags=["Entity Cards"])
async def clear_upstream_cooldown(request: Request, body: CooldownClearRequest):
    _require_master(request)
    provider_config = _provider_config_or_404(_capture_runtime_snapshot(request).config_loader, body.provider)
    if body.key_fingerprint not in {key["fingerprint"] for key in _provider_keys(provider_config)}:
        raise HTTPException(status_code=404, detail="Configured upstream key not found.")
    cleared = _capture_app_services(request).upstream_routing_state.clear_cooldown(
        body.provider, body.key_fingerprint, model=body.model
    )
    logger.info(
        "Cooldown cleared by master: provider=%s key=%s model=%s targets=%d",
        body.provider, body.key_fingerprint, body.model or "*", cleared,
    )
    return {"provider": body.provider, "key_fingerprint": body.key_fingerprint, "model": body.model, "cleared": cleared}


# ── pages ─────────────────────────────────────────────────────────────────────

async def _serve_page(filename: str) -> HTMLResponse:
    path = HTML_DIR / filename
    if not path.exists():
        logger.error("Entity card page not found at %s", path)
        raise HTTPException(status_code=404, detail="Page not found.")
    return HTMLResponse(content=await get_template(path))


@router.get("/ui/provider", response_class=HTMLResponse, tags=["Usage Stats UI"])
async def get_provider_card_page(request: Request):
    """Serves the provider card page; the provider is chosen by ``?name=``."""
    return await _serve_page("provider-card.html")


@router.get("/ui/model", response_class=HTMLResponse, tags=["Usage Stats UI"])
async def get_model_card_page(request: Request):
    """Serves the gateway model card page; the model is chosen by ``?name=``."""
    return await _serve_page("model-card.html")
