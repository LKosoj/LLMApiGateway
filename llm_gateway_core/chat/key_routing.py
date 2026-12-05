"""Upstream key routing for chat providers: key pools, affinity and request scopes."""

from fastapi import Request

from ..config.loader import resolve_provider_api_keys, resolve_provider_api_key_value
from ..config.settings import settings
from ..services.upstream_routing_state import UpstreamKeyCandidate, fingerprint_api_key
from ..utils.api_keys import split_api_keys

ANTHROPIC_API_KEY_HEADER_NAME = "X-Api-Key"


def _provider_key_routing_strategy(provider_config: object, pool_config: object | None) -> str:
    pool_strategy = getattr(pool_config, "strategy", None)
    if pool_strategy:
        return str(pool_strategy)
    routing_config = getattr(provider_config, "routing", None)
    return str(getattr(routing_config, "strategy", "round-robin"))


def _provider_key_routing_affinity_enabled(provider_config: object, pool_config: object | None) -> bool:
    pool_affinity = getattr(pool_config, "session_affinity", None)
    if pool_affinity is not None:
        return bool(pool_affinity)
    routing_config = getattr(provider_config, "routing", None)
    return bool(getattr(routing_config, "session_affinity", False))


def _provider_key_routing_affinity_header(provider_config: object, pool_config: object | None) -> str:
    pool_header = getattr(pool_config, "session_affinity_header", None)
    if pool_header:
        return str(pool_header)
    routing_config = getattr(provider_config, "routing", None)
    return str(getattr(routing_config, "session_affinity_header", "X-Session-Id"))


def _provider_key_routing_affinity_ttl(provider_config: object, pool_config: object | None) -> int:
    pool_ttl = getattr(pool_config, "session_affinity_ttl_seconds", None)
    if pool_ttl is not None:
        return int(pool_ttl)
    routing_config = getattr(provider_config, "routing", None)
    return int(getattr(routing_config, "session_affinity_ttl_seconds", 3600))


def _upstream_key_candidates_for_provider(
    provider_name: str,
    provider_config: object,
    pool_name: str | None,
) -> tuple[list[UpstreamKeyCandidate], object | None, str]:
    if not pool_name:
        if not getattr(provider_config, "apikey", None) and getattr(provider_config, "upstream_key_pools", None):
            raise ValueError("fallback rule must specify upstream_key_pool for this pool-only provider.")
        api_keys = resolve_provider_api_keys(getattr(provider_config, "apikey", None))
        return (
            [UpstreamKeyCandidate(api_key=api_key, order=index) for index, api_key in enumerate(api_keys)],
            None,
            "default",
        )

    pools = getattr(provider_config, "upstream_key_pools", None)
    pool_config = pools.get(pool_name) if isinstance(pools, dict) else None
    if pool_config is None:
        raise ValueError(f"upstream_key_pool '{pool_name}' is not configured for provider.")

    candidates: list[UpstreamKeyCandidate] = []
    for key_index, key_spec in enumerate(pool_config.keys):
        if not getattr(key_spec, "enabled", True):
            continue
        resolved_value = resolve_provider_api_key_value(key_spec.apikey)
        for split_index, api_key in enumerate(split_api_keys(resolved_value)):
            candidate_id = key_spec.id
            if candidate_id and "," in str(resolved_value):
                candidate_id = f"{candidate_id}:{split_index}"
            candidates.append(
                UpstreamKeyCandidate(
                    api_key=api_key,
                    order=len(candidates),
                    priority=int(getattr(key_spec, "priority", 0)),
                    candidate_id=candidate_id or f"{pool_name}:{key_index}:{split_index}",
                )
            )

    if not candidates:
        raise ValueError(f"upstream_key_pool '{pool_name}' for provider has no enabled keys.")
    return candidates, pool_config, pool_name


def _extract_authorization_token(auth_header: str) -> str:
    parts = auth_header.split()
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1]:
        return parts[1]

    return auth_header


def _extract_gateway_auth_token_from_request(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    if auth_header:
        return _extract_authorization_token(auth_header)

    return request.headers.get(ANTHROPIC_API_KEY_HEADER_NAME, "")


def _auth_scope_for_request(request: Request) -> str:
    api_key_id = getattr(request.state, "api_key_id", None)
    if api_key_id is not None:
        return f"user:{api_key_id}"
    role = getattr(request.state, "api_key_role", "master")
    if role != "master":
        return f"role:{role}"
    token = _extract_gateway_auth_token_from_request(request) or settings.gateway_api_key
    return f"master:{fingerprint_api_key(token)}"


def _affinity_scope_for_request(request: Request) -> str:
    return _auth_scope_for_request(request)


def _rotation_scope_for_request(request: Request) -> str:
    return _auth_scope_for_request(request)
