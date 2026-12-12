"""Provider topology endpoint.

Returns a ReactFlow-compatible routing map describing how gateway models route
to providers via their fallback chains, enriched with live provider health,
active request counts and penalty scores.

Graph structure (three tiers):
- ``gateway`` — the central node.
- ``model:<gateway_model_name>`` — one per fallback rule.
- ``provider:<name>`` — the union of configured providers and any provider
  referenced by a fallback target. A provider referenced by a rule but missing
  from the configuration is marked ``health: "invalid"`` / ``configured: false``.

Edges:
- ``gateway -> model:<name>`` (``alias``) — structural.
- ``model:<name> -> provider:<p>`` (``fallback``) — one per provider reached by
  the rule's ``fallback_models``; multiple targets on the same provider collapse
  into a single edge carrying the minimum priority and the list of models.
- ``model:<name> -> provider:<p>`` (``context_overflow``) — the optional
  ``context_overflow_fallback`` target.

Access rules:
- Master key: sees all providers and all active requests.
- Virtual key: sees all providers, but active_requests counts are
  filtered to the caller's own requests only.
- Anonymous: 401 (handled by auth middleware).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from llm_gateway_core.config.paths import STATIC_DIR
from llm_gateway_core.middleware.auth import ROLE_MASTER, ROLE_USER
from llm_gateway_core.services.upstream_routing_state import CircuitBreakerSettings
from llm_gateway_core.utils.html_cache import get_template
from llm_gateway_core.utils.ttl_cache import AsyncTtlCache

if TYPE_CHECKING:
    from llm_gateway_core.services.runtime_config import AppServices, RuntimeSnapshot

logger = logging.getLogger(__name__)

router = APIRouter()

_topology_cache = AsyncTtlCache(5.0, max_entries=128)


def _capture_app_services(request: Request) -> "AppServices":
    return cast("AppServices", request.app.state.services)


def _capture_runtime_snapshot(request: Request) -> "RuntimeSnapshot":
    return cast("RuntimeSnapshot", request.state.runtime_snapshot)


def _effective_scope(request: Request) -> tuple[str, int | None]:
    role = getattr(request.state, "api_key_role", None)
    if role == ROLE_MASTER:
        return role, None
    if role == ROLE_USER:
        key_id = getattr(request.state, "api_key_id", None)
        if type(key_id) is int and key_id > 0:
            return role, key_id
    raise HTTPException(status_code=401, detail="Authentication required.")


def _provider_health_from_rows(provider_rows: list[dict[str, Any]]) -> str:
    """Return worst health status for a provider's pre-grouped status rows."""
    if not provider_rows:
        return "ok"
    statuses = {r.get("health_status", "ok") for r in provider_rows}
    if "error" in statuses:
        return "error"
    if "invalid" in statuses:
        return "invalid"
    return "ok"


def _provider_health(provider: str, status_rows: list[dict[str, Any]]) -> str:
    """Return worst health status for a provider across all its models/keys."""
    return _provider_health_from_rows(
        [r for r in status_rows if r.get("provider") == provider]
    )


def _provider_penalty_from_rows(provider_rows: list[dict[str, Any]]) -> float:
    """Return max penalty score for a provider's pre-grouped status rows."""
    if not provider_rows:
        return 0.0
    return max(float(r.get("penalty_score", 0.0)) for r in provider_rows)


def _provider_penalty(provider: str, status_rows: list[dict[str, Any]]) -> float:
    """Return max penalty score for a provider."""
    return _provider_penalty_from_rows(
        [r for r in status_rows if r.get("provider") == provider]
    )


def _provider_models_from_rows(provider_rows: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for r in provider_rows:
        model = r.get("model", "")
        if model and model not in seen:
            seen.add(model)
            result.append(model)
    return sorted(result)


def _provider_models(provider: str, status_rows: list[dict[str, Any]]) -> list[str]:
    return _provider_models_from_rows(
        [r for r in status_rows if r.get("provider") == provider]
    )


def _provider_circuit_breaker(
    upstream_state: Any, provider: str, provider_config: Any
) -> dict[str, Any] | None:
    """Breaker snapshot for a provider with a ``circuit_breaker`` block, else None."""
    settings = CircuitBreakerSettings.from_config(getattr(provider_config, "circuit_breaker", None))
    if settings is None:
        return None
    return upstream_state.circuit_breaker_snapshot(provider, settings)


def _referenced_providers(fallback_rules: dict[str, Any]) -> set[str]:
    """Collect every provider name referenced by any fallback target."""
    referenced: set[str] = set()
    for cfg in fallback_rules.values():
        if not isinstance(cfg, dict):
            continue
        for fm in cfg.get("fallback_models") or []:
            provider = fm.get("provider")
            if provider:
                referenced.add(provider)
        ctx = cfg.get("context_overflow_fallback")
        if isinstance(ctx, dict) and ctx.get("provider"):
            referenced.add(ctx["provider"])
    return referenced


@router.get("/ui/topology", response_class=HTMLResponse, tags=["Topology UI"])
async def get_topology_page(request: Request) -> HTMLResponse:
    html_path = STATIC_DIR / "topology.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Topology page not found.")
    try:
        return HTMLResponse(content=await get_template(html_path))
    except Exception as exc:
        logger.exception("Error reading topology HTML")
        raise HTTPException(status_code=500, detail="Could not load topology page.") from exc


@router.get("/topology", tags=["Topology"])
async def get_topology(request: Request) -> JSONResponse:
    """Return the routing-map topology graph for the ReactFlow UI."""
    role, key_id = _effective_scope(request)
    is_master = role == ROLE_MASTER
    services = _capture_app_services(request)
    runtime_snapshot = _capture_runtime_snapshot(request)
    config_loader = runtime_snapshot.config_loader
    registry = services.active_requests_registry
    upstream_state = services.upstream_routing_state
    cache_key = (runtime_snapshot.generation, role, key_id)

    async def _build() -> dict[str, Any]:
        providers_config: dict[str, Any] = config_loader.providers_config or {}
        fallback_rules: dict[str, Any] = config_loader.fallback_rules or {}
        active_records = registry.list_records(api_key_id=None if is_master else key_id)

        status_rows: list[dict[str, Any]] = upstream_state.get_status_rows()
        rows_by_provider: dict[str, list[dict[str, Any]]] = {}
        for row in status_rows:
            prov = row.get("provider")
            if prov:
                rows_by_provider.setdefault(prov, []).append(row)

        # Active request tallies. Each record carries both ``gateway_model`` and
        # ``provider`` once routing is resolved, so we can attribute live traffic
        # to the exact ``model -> provider`` edge — not just the provider node.
        active_by_provider: dict[str, int] = {}
        active_by_model: dict[str, int] = {}
        active_by_route: dict[tuple[str, str], int] = {}
        for rec in active_records:
            prov = rec.get("provider")
            gm = rec.get("gateway_model")
            if prov:
                active_by_provider[prov] = active_by_provider.get(prov, 0) + 1
            if gm:
                active_by_model[gm] = active_by_model.get(gm, 0) + 1
            if prov and gm:
                key = (gm, prov)
                active_by_route[key] = active_by_route.get(key, 0) + 1

        # Provider set = configured providers (stable order) followed by any
        # provider referenced only by a rule (sorted for determinism).
        configured = list(providers_config.keys())
        extra = sorted(_referenced_providers(fallback_rules) - set(configured))
        all_providers = [*configured, *extra]

        nodes: list[dict[str, Any]] = [
            {
                "id": "gateway",
                "type": "central",
                "label": "LLM Gateway",
                "data": {},
                "position": {"x": 0, "y": 0},
            }
        ]

        health_by_provider: dict[str, str] = {}

        # Provider tier (right column in the frontend layout).
        for i, pname in enumerate(all_providers):
            is_configured = pname in providers_config
            provider_rows = rows_by_provider.get(pname, [])
            health = _provider_health_from_rows(provider_rows) if is_configured else "invalid"
            health_by_provider[pname] = health
            nodes.append(
                {
                    "id": f"provider:{pname}",
                    "type": "provider",
                    "label": pname,
                    "data": {
                        "health": health,
                        "configured": is_configured,
                        "active_requests": active_by_provider.get(pname, 0),
                        "penalty": _provider_penalty_from_rows(provider_rows),
                        "models": _provider_models_from_rows(provider_rows),
                        "circuit_breaker": _provider_circuit_breaker(
                            upstream_state, pname, providers_config.get(pname)
                        ),
                    },
                    "position": {"x": 600, "y": i * 100},
                }
            )

        edges: list[dict[str, Any]] = []

        # Model tier (middle column) + routing edges.
        for mi, gm in enumerate(fallback_rules.keys()):
            cfg = fallback_rules.get(gm) or {}
            model_active = active_by_model.get(gm, 0)

            flags = {
                "rotate_models": bool(cfg.get("rotate_models", False)),
                "dynamic_penalty": bool(cfg.get("dynamic_penalty", False)),
                "strip_think_tags": bool(cfg.get("strip_think_tags", False)),
                "compress_tool_results": bool(cfg.get("compress_tool_results", False)),
            }

            # Ordered chain (for the detail panel) + per-provider aggregation
            # (for the edges). ``priority`` is the 1-based step in the chain.
            chain: list[dict[str, Any]] = []
            prov_agg: dict[str, dict[str, Any]] = {}
            for idx, fm in enumerate(cfg.get("fallback_models") or []):
                provider = fm.get("provider")
                model = fm.get("model")
                step = idx + 1
                chain.append(
                    {
                        "priority": step,
                        "provider": provider,
                        "model": model,
                        "retry_count": fm.get("retry_count"),
                        "retry_delay": fm.get("retry_delay"),
                    }
                )
                if not provider:
                    continue
                agg = prov_agg.setdefault(
                    provider, {"priority": step, "models": [], "steps": []}
                )
                agg["priority"] = min(agg["priority"], step)
                if model and model not in agg["models"]:
                    agg["models"].append(model)
                agg["steps"].append(step)

            model_data: dict[str, Any] = {
                "active_requests": model_active,
                "flags": flags,
                "max_total_attempts": cfg.get("max_total_attempts"),
                "chain": chain,
            }

            ctx = cfg.get("context_overflow_fallback")
            ctx_target: dict[str, Any] | None = None
            if isinstance(ctx, dict) and ctx.get("provider"):
                ctx_target = {"provider": ctx.get("provider"), "model": ctx.get("model")}
                model_data["context_overflow"] = ctx_target

            nodes.append(
                {
                    "id": f"model:{gm}",
                    "type": "model",
                    "label": gm,
                    "data": model_data,
                    "position": {"x": 300, "y": mi * 100},
                }
            )

            edges.append(
                {
                    "id": f"gateway->model:{gm}",
                    "source": "gateway",
                    "target": f"model:{gm}",
                    "type": "alias",
                    "animated": model_active > 0,
                    "data": {"active": model_active},
                }
            )

            for provider, agg in prov_agg.items():
                route_active = active_by_route.get((gm, provider), 0)
                edges.append(
                    {
                        "id": f"model:{gm}->provider:{provider}",
                        "source": f"model:{gm}",
                        "target": f"provider:{provider}",
                        "type": "fallback",
                        "animated": route_active > 0,
                        "data": {
                            "kind": "fallback",
                            "priority": agg["priority"],
                            "steps": agg["steps"],
                            "models": agg["models"],
                            "active": route_active,
                        },
                    }
                )

            if ctx_target:
                provider = ctx_target["provider"]
                edges.append(
                    {
                        "id": f"model:{gm}->provider:{provider}:ctx",
                        "source": f"model:{gm}",
                        "target": f"provider:{provider}",
                        "type": "context_overflow",
                        "animated": False,
                        "data": {
                            "kind": "context_overflow",
                            "models": [ctx_target["model"]] if ctx_target.get("model") else [],
                        },
                    }
                )

        return {
            "nodes": nodes,
            "edges": edges,
            "active_count_by_provider": active_by_provider,
            "health_by_provider": health_by_provider,
        }

    result = await _topology_cache.get_or_compute(cache_key, _build)
    return JSONResponse(content=result)
