"""Entry points of the chat engine: the per-target attempt and the dispatch wrappers.

Both wrappers read their collaborators from this module's globals at call time
(``make_llm_request``, ``asyncio``, ``logging``, ``classify_error``,
``resolve_provider_auth_material``, ``make_opencode_zen_request`` and the
``*_impl`` functions), so these globals are the single patch seam for tests.
"""

import asyncio
import logging
from collections.abc import Mapping
from functools import partial

from fastapi import Request

from ..db.fallback_events_db import FallbackEventsDB
from ..services.error_classifier import classify_error
from ..services.opencode_zen import make_opencode_zen_request
from ..services.provider_auth import resolve_provider_auth_material
from ..services.request_handler import make_llm_request
from ..services.stream_observation import StreamObservationCapacity
from ..services.upstream_latency_stats import UpstreamLatencyStats
from ..services.upstream_routing_state import UpstreamRoutingState
from ..utils.usage_tracking import ModelCostRates
from .accounting import ChatTerminalHandoff
from .attempt import attempt_model_fallback_rule as _attempt_model_fallback_rule_impl
from .dispatch import dispatch_chat_request as _dispatch_chat_request_impl


async def _attempt_model_fallback_rule(
    request: Request,
    http_client: object,
    providers_config: dict,
    requested_model: str,
    request_body_json: dict,
    model_fallback_rule: dict,
    is_streaming: bool,
    attempt_label: str = "fallback model",
    *,
    proxy_http_clients: Mapping[str, object],
    upstream_routing_state: UpstreamRoutingState,
    fallback_events_db: FallbackEventsDB | None = None,
    request_id: str | None = None,
    attempt_number_start: int = 1,
    total_attempts_budget: int | None = None,
    stop_after_context_overflow: bool = False,
    stop_on_client_disconnect: bool = False,
    chat_accounting_handoff: ChatTerminalHandoff | None = None,
    cost_rate_registry: Mapping[tuple[str, str], ModelCostRates] | None = None,
    stream_observation_capacity: StreamObservationCapacity | None = None,
    stream_event_max_bytes: int | None = None,
    latency_stats: UpstreamLatencyStats | None = None,
) -> tuple[object | None, str | None, int]:
    """Attempt a single provider+model, optionally retrying.

    ``total_attempts_budget`` enforces a *chain-wide* cap on the number of
    upstream calls: every attempt (initial or retry, regular or sub-provider)
    decrements the budget. When the budget is exhausted, the function returns
    immediately with the last error so the caller does not advance to the next
    fallback model. ``None`` disables the cap (legacy behavior).
    """
    request_hook = make_llm_request
    if model_fallback_rule.get("provider") == "opencode-zen":
        request_hook = partial(
            make_opencode_zen_request, make_llm_request, request,
            stream_observation_capacity=stream_observation_capacity,
            stream_event_max_bytes=stream_event_max_bytes,
            stream_request_id=request_id,
        )
    return await _attempt_model_fallback_rule_impl(
        request,
        http_client,
        providers_config,
        requested_model,
        request_body_json,
        model_fallback_rule,
        is_streaming,
        attempt_label,
        proxy_http_clients=proxy_http_clients,
        upstream_routing_state=upstream_routing_state,
        fallback_events_db=fallback_events_db,
        request_id=request_id,
        attempt_number_start=attempt_number_start,
        total_attempts_budget=total_attempts_budget,
        stop_after_context_overflow=stop_after_context_overflow,
        stop_on_client_disconnect=stop_on_client_disconnect,
        chat_accounting_handoff=chat_accounting_handoff,
        cost_rate_registry=cost_rate_registry,
        stream_observation_capacity=stream_observation_capacity,
        stream_event_max_bytes=stream_event_max_bytes,
        latency_stats=latency_stats,
        make_llm_request_hook=request_hook,
        asyncio_hook=asyncio,
        logging_hook=logging,
        classify_error_hook=classify_error,
        resolve_provider_auth_material_hook=resolve_provider_auth_material,
    )


async def _dispatch_chat_request(
    request: Request,
    request_body_json: dict,
    *,
    enforce_model_access: bool = True,
    accounting_handoff: ChatTerminalHandoff | None = None,
):
    return await _dispatch_chat_request_impl(
        request,
        request_body_json,
        enforce_model_access=enforce_model_access,
        accounting_handoff=accounting_handoff,
        attempt_model_fallback_rule_hook=_attempt_model_fallback_rule,
        logging_hook=logging,
        dispatch_chat_request_hook=_dispatch_chat_request,
    )
