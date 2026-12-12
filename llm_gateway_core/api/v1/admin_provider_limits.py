"""Master-only view of API provider limits: config, gateway-side usage, provider-reported limits.

Configured limits come from ``upstream_limits`` of a provider (applied per
upstream key) and of its models (``models.<id>.upstream_limits``). Usage is what
the gateway itself counted in ``UpstreamRoutingState`` (requests and tokens over
the last minute and day per provider/model/key). Observed limits are the ones the
provider reported in response headers or error bodies. Upstream keys are shown
only as fingerprints.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from llm_gateway_core.api.v1.stats import (
    _capture_app_services,
    _capture_runtime_snapshot,
    _is_master_caller,
)

logger = logging.getLogger(__name__)

admin_provider_limits_router = APIRouter()

_LIMIT_FIELDS = ("rpm", "rpd", "tpm", "tpd", "max_concurrency")


def _limits_dict(value: Any) -> dict[str, int]:
    """Configured limits as a plain ``{field: int}`` dict without empty fields."""
    if value is None:
        return {}
    raw = value.model_dump(exclude_none=True) if hasattr(value, "model_dump") else value
    if not isinstance(raw, Mapping):
        return {}
    return {name: int(raw[name]) for name in _LIMIT_FIELDS if raw.get(name) is not None and raw.get(name) != ""}


def _model_limits(provider_config: Any) -> dict[str, dict[str, int]]:
    models = getattr(provider_config, "models", None)
    if not isinstance(models, Mapping):
        return {}
    result: dict[str, dict[str, int]] = {}
    for model, metadata in models.items():
        if not isinstance(metadata, Mapping):
            continue
        limits = _limits_dict(metadata.get("upstream_limits"))
        if limits:
            result[str(model)] = limits
    return result


def _observed(raw: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    observed: dict[str, dict[str, Any]] = {}
    for axis, entry in raw.items():
        reset = entry.get("reset_in_seconds")
        observed[axis] = {
            "limit": entry.get("limit"),
            "remaining": entry.get("remaining"),
            "reset_in_seconds": None if reset is None else max(0, round(reset)),
            "source": entry.get("source"),
            "observed_at": entry.get("observed_at"),
        }
    return observed


def _build_provider_limits(providers_config: Mapping[str, Any], status_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows_by_provider: dict[str, list[dict[str, Any]]] = {}
    for row in status_rows:
        rows_by_provider.setdefault(str(row.get("provider")), []).append(row)

    providers: list[dict[str, Any]] = []
    for name in sorted(set(providers_config) | set(rows_by_provider)):
        config = providers_config.get(name)
        provider_limits = _limits_dict(getattr(config, "upstream_limits", None))
        model_limits = _model_limits(config)
        keys = []
        for row in sorted(
            rows_by_provider.get(name, []),
            key=lambda item: (str(item.get("model")), str(item.get("upstream_key_fingerprint"))),
        ):
            observed = _observed(row.get("observed_limits") or {})
            model = str(row.get("model"))
            if not observed and not provider_limits and model not in model_limits:
                continue
            keys.append(
                {
                    "model": model,
                    "upstream_key_fingerprint": row.get("upstream_key_fingerprint"),
                    "usage": {
                        "requests_last_minute": row.get("requests_last_minute", 0),
                        "requests_last_day": row.get("requests_last_day", 0),
                        "tokens_last_minute": row.get("tokens_last_minute", 0),
                        "tokens_last_day": row.get("tokens_last_day", 0),
                    },
                    "observed": observed,
                }
            )
        if not (provider_limits or model_limits or any(key["observed"] for key in keys)):
            continue
        providers.append(
            {
                "provider": name,
                "limits": provider_limits,
                "models": [{"model": model, "limits": limits} for model, limits in sorted(model_limits.items())],
                "keys": keys,
            }
        )
    return providers


@admin_provider_limits_router.get("/admin/provider-limits", response_class=JSONResponse)
async def get_provider_limits(request: Request) -> JSONResponse:
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="This endpoint is reserved for the master API key")
    providers_config = _capture_runtime_snapshot(request).config_loader.providers_config or {}
    status_rows = _capture_app_services(request).upstream_routing_state.get_status_rows()
    return JSONResponse(content={"providers": _build_provider_limits(providers_config, status_rows)})
