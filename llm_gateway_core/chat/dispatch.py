import logging
import math
import random
import re
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import anyio
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from ..config.settings import settings
from ..api.error_envelope import StructuredHTTPException
from ..middleware.auth import ROLE_MASTER
from ..services.access_control import enforce_virtual_key_access
from ..services.accounting import (
    AccountingError,
    AccountingErrorCode,
    AccountingValidationError,
)
from ..services.active_requests import update_active_request
from ..services.capability_guard import (
    NO_CAPABLE_MODEL_ERROR_CODE,
    filter_capable_candidates,
)
from ..services.error_classifier import _is_context_overflow_error
from ..services.chat_accounting import ObservedChatResponse
from ..services import fusion_keepalive
from ..services.model_policy import resolve_model_name
from ..services.rejection_audit import record_request_rejection
from ..services.request_handler import (
    LocalStreamObservationError,
    MAX_RETRY_AFTER_SECONDS,
)
from ..services.model_selection_strategy import StrategyPriceMissingError, order_by_strategy
from ..services.upstream_routing_state import UpstreamRoutingState, is_circuit_open_reason
from ..utils.log_redaction import redact_payload_for_log
from ..utils.provider_error_redaction import redact_provider_error_text
from ..utils.usage_tracking import (
    ModelCostRates,
    estimate_attempt_reservation_usd,
    estimate_prompt_tokens,
)
from .accounting import (
    ChatTerminalHandoff,
    ChatTerminalOwner,
    get_chat_reservation_owner,
)
from .key_routing import _auth_scope_for_request, _rotation_scope_for_request
from .model_behavior import (
    ModelBehaviorFailureDetail,
    detect_leading_ideograph_non_stream,
)
from .sanitizers import (
    expects_json_object_response as _expects_json_object_response,
    response_format_type as _response_format_type,
    sanitize_json_object_response_content as _sanitize_json_object_response_content,
    sanitize_openai_response_citations as _sanitize_openai_response_citations,
    sanitize_openai_response_content_think_tags as _sanitize_openai_response_content_think_tags,
)
from .streaming import (
    _sanitize_anthropic_response_content_think_tags,
    _sanitize_anthropic_stream_think_tags,
    _sanitize_openai_json_object_stream,
    _sanitize_openai_stream_citations,
    _sanitize_openai_stream_think_tags,
    _sanitize_openai_stream_tool_call_rescue,
    detect_leading_ideograph_stream,
)
from ..services.response_schema_validation import (
    InvalidResponseSchemaError,
    response_validator_for_request_async,
)
from ..services.tool_call_rescue import (
    build_tool_schema_map,
    repair_tool_arguments,
    rescue_inline_tool_calls,
)

if TYPE_CHECKING:
    from ..db.model_rotation_db import ModelRotationDB
    from ..services.runtime_config import AppServices, RuntimeSnapshot

TEMPORARY_MODEL_FAILURE_MARKERS = (
    "currently overloaded",
    "engine is overloaded",
    "overloaded",
    "rate_limit",
    "rate limit",
    "too many requests",
    "try again later",
    "temporarily unavailable",
    "temporary unavailable",
    "service unavailable",
)
TEMPORARY_MODEL_FAILURE_STATUS_RE = re.compile(
    r"\b(?:downstream\s+error|http|status(?:\s+code)?|error)\s*(429|5[0-9]{2})\b",
    re.IGNORECASE,
)
# Master-only header pinning one provider for a single chat request; see
# `_resolve_direct_provider`.
DIRECT_PROVIDER_HEADER = "X-LLMGateway-Provider"
# A Retry-After longer than this means the upstream will not recover within a
# useful local wait: the rule gives up immediately and the chain moves on.
RETRY_AFTER_SKIP_THRESHOLD_SECONDS = 10.0
# Client errors that repeat verbatim on the same target; retrying locally only
# burns the attempt budget before the chain reaches the next model.
NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
CLIENT_DISCONNECT_POLL_SECONDS = 0.5
CLIENT_CLOSED_REQUEST_STATUS_CODE = 499


def _require_model_rotation_db(request: Request) -> "ModelRotationDB":
    services = cast("AppServices", request.app.state.services)
    return services.model_rotation_db


def _is_temporary_model_failure(error_detail: object) -> bool:
    if not error_detail:
        return False

    # skipBench: a degenerate model *behavior* (empty completion, ignored
    # JSON format, ...) is not an upstream/key problem, so it must never
    # schedule a cooldown or apply_penalty via record_failure(temporary=...).
    if getattr(error_detail, "behavior_class", None):
        return False

    status_code = getattr(error_detail, "status_code", None)
    try:
        status_code_int = int(status_code)
    except (TypeError, ValueError):
        status_code_int = None
    if status_code_int == 429 or (status_code_int is not None and 500 <= status_code_int <= 599):
        return True

    lower_error_text = str(error_detail).lower()
    if (
        "readtimeout" in lower_error_text
        or "read timed out" in lower_error_text
        or "connecttimeout" in lower_error_text
        or "connect timed out" in lower_error_text
        or "connecterror" in lower_error_text
        or "connection refused" in lower_error_text
    ):
        return True
    if '"code":"429"' in lower_error_text or TEMPORARY_MODEL_FAILURE_STATUS_RE.search(lower_error_text):
        return True
    return any(marker in lower_error_text for marker in TEMPORARY_MODEL_FAILURE_MARKERS)


def _request_has_tools(request_body_json: dict) -> bool:
    tools = request_body_json.get("tools")
    return isinstance(tools, list) and bool(tools)


def _apply_tool_call_rescue(response_data: dict, request_body_json: dict) -> ModelBehaviorFailureDetail | None:
    """Rescue/repair tool calls in a non-streaming OpenAI-shaped ``response_data``.

    If the message already carries structural ``tool_calls``, only
    ``repair_tool_arguments`` is applied to each of them (content is left
    untouched). Otherwise, ``rescue_inline_tool_calls`` is attempted against
    the plain-text content; on success the message is rewritten in place
    (``tool_calls``/``content``/``finish_reason``); on a detected-but-unparsable
    dialect, a ``ModelBehaviorFailureDetail`` is returned so the caller can
    treat this attempt as a model-behavior failure (same as ``empty_completion``).
    """
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return None
    message = first_choice.get("message")
    if not isinstance(message, dict):
        return None

    tool_schema_map = build_tool_schema_map(request_body_json.get("tools"))

    existing_tool_calls = message.get("tool_calls")
    if isinstance(existing_tool_calls, list) and existing_tool_calls:
        for tool_call in existing_tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                continue
            schema = tool_schema_map.get(function.get("name"), {})
            function["arguments"] = repair_tool_arguments(arguments, schema)
        return None

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return None

    rescue_result = rescue_inline_tool_calls(content, tool_schema_map)
    if rescue_result.failed:
        return ModelBehaviorFailureDetail(
            "Model emitted an unparsed tool-call dialect that could not be repaired.",
            behavior_class="unparsed_tool_call_dialect",
        )
    if not rescue_result.tool_calls:
        return None

    synthesized_tool_calls = []
    for index, call in enumerate(rescue_result.tool_calls):
        schema = tool_schema_map.get(call.name, {})
        synthesized_tool_calls.append(
            {
                "id": f"call_rescued_{index}",
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": repair_tool_arguments(call.arguments, schema),
                },
            }
        )

    message["tool_calls"] = synthesized_tool_calls
    message["content"] = rescue_result.cleaned_text
    first_choice["finish_reason"] = "tool_calls"
    return None


def _finalize_chat_success_response(
    response_data: object,
    requested_model: str,
    request_body_json: dict,
    *,
    strip_think_tags: bool = False,
    tool_call_rescue: bool = False,
    is_anthropic_raw: bool = False,
    is_anthropic_provider: bool = False,
) -> object:
    # Native Anthropic replies bypass the OpenAI round-trip and therefore the
    # OpenAI-shaped sanitizers below. Handle the flag in their own shape; the
    # JSON-object sanitization stays OpenAI-only and is intentionally untouched.
    # Tool-call rescue is also OpenAI-shape-only (see attempt_model_fallback_rule)
    # and never applies here.
    if is_anthropic_raw:
        if strip_think_tags:
            if isinstance(response_data, dict):
                _sanitize_anthropic_response_content_think_tags(response_data, requested_model)
            elif isinstance(response_data, StreamingResponse):
                return _sanitize_anthropic_stream_think_tags(response_data, requested_model)
        return response_data

    expects_json_object_response = _expects_json_object_response(request_body_json)

    if isinstance(response_data, dict):
        if expects_json_object_response:
            # json_schema requests reached the strip_think_tags elif below
            # before Package D widened JSON_OBJECT_RESPONSE_FORMAT_TYPES to
            # cover them, so think tags were always stripped for that
            # combination. Keep that guarantee for content the JSON sanitizer
            # leaves untouched (extraction failure); json_object keeps its
            # historical semantics (no think-strip) unchanged. The streaming
            # branch needs no such gate: _sanitize_openai_json_object_stream
            # already strips think blocks unconditionally at the delta level.
            if strip_think_tags and _response_format_type(request_body_json) == "json_schema":
                _sanitize_openai_response_content_think_tags(response_data, requested_model)
            _sanitize_json_object_response_content(response_data, requested_model)
        else:
            if strip_think_tags:
                _sanitize_openai_response_content_think_tags(response_data, requested_model)
            _sanitize_openai_response_citations(response_data, requested_model)
        return response_data

    if isinstance(response_data, StreamingResponse):
        if expects_json_object_response:
            return _sanitize_openai_json_object_stream(response_data, requested_model)
        if strip_think_tags:
            response_data = _sanitize_openai_stream_think_tags(response_data, requested_model)
        # Mirror the non-stream gate (attempt_model_fallback_rule's
        # tool_call_rescue_enabled = ... and not is_anthropic_provider): a
        # native Anthropic provider must never have rescue applied, streaming
        # or not, regardless of whether the client asked for the OpenAI shape
        # (in which case _anthropic_stream_to_openai already reshaped the SSE
        # stream to look OpenAI-compatible by this point).
        if tool_call_rescue and not is_anthropic_provider and _request_has_tools(request_body_json):
            response_data = _sanitize_openai_stream_tool_call_rescue(
                response_data,
                requested_model,
                build_tool_schema_map(request_body_json.get("tools")),
            )
        response_data = _sanitize_openai_stream_citations(response_data, requested_model)
        return response_data

    return response_data


def _provider_switches_on_leading_ideograph(providers_config: object, provider_name: object) -> bool:
    if not isinstance(providers_config, Mapping) or not isinstance(provider_name, str) or not provider_name:
        return False
    provider_config = providers_config.get(provider_name)
    return getattr(provider_config, "switch_on_leading_ideograph", None) is True


_PROVIDER_TEXT_SKIP_BEHAVIORS = frozenset({"leading_ideograph", "mixed_script_word"})


def _remember_ideograph_provider_skip(request: Request, provider_name: object) -> None:
    if not isinstance(provider_name, str) or not provider_name:
        return
    skipped = getattr(request.state, "llmgateway_ideograph_skip_providers", None)
    if not isinstance(skipped, set):
        skipped = set()
        request.state.llmgateway_ideograph_skip_providers = skipped
    skipped.add(provider_name)


async def _apply_leading_ideograph_check(
    response_data: object,
    error_detail: object,
    *,
    providers_config: object,
    provider_name: object,
    provider_model: object,
    is_streaming: bool,
    is_anthropic_provider: bool,
    close_stream,
    max_event_bytes,
) -> tuple[object, object]:
    """When the provider asked for it, reject an ideograph or a mixed-alphabet word."""
    if error_detail is not None or response_data is None:
        return response_data, error_detail
    if not _provider_switches_on_leading_ideograph(providers_config, provider_name):
        return response_data, error_detail
    if is_streaming:
        if not isinstance(response_data, StreamingResponse):
            return response_data, error_detail
        stream_response = response_data
        try:
            checked_response, checked_error = await detect_leading_ideograph_stream(
                stream_response,
                is_anthropic_provider=is_anthropic_provider,
                max_event_bytes=max_event_bytes,
            )
        except BaseException:
            await close_stream(stream_response)
            raise
        if checked_error is not None:
            await close_stream(stream_response)
            if checked_error.behavior_class == "mixed_script_word":
                logging.warning(
                    "Fallback triggered by provider setting switch_on_leading_ideograph: "
                    "a single word from model '%s' via provider '%s' mixes letters "
                    "from different alphabets. Skipping this provider.",
                    provider_model,
                    provider_name,
                )
            else:
                logging.warning(
                    "Fallback triggered by provider setting switch_on_leading_ideograph: "
                    "the first response chunk from model '%s' via provider '%s' contains an ideograph. "
                    "Skipping this provider.",
                    provider_model,
                    provider_name,
                )
            return None, checked_error
        return checked_response, error_detail

    behavior_detail = detect_leading_ideograph_non_stream(
        response_data,
        is_anthropic_provider=is_anthropic_provider,
    )
    if behavior_detail is None:
        return response_data, error_detail
    if behavior_detail.behavior_class == "mixed_script_word":
        logging.warning(
            "Fallback triggered by provider setting switch_on_leading_ideograph: "
            "a single word from model '%s' via provider '%s' mixes letters "
            "from different alphabets. Skipping this provider.",
            provider_model,
            provider_name,
        )
    else:
        logging.warning(
            "Fallback triggered by provider setting switch_on_leading_ideograph: "
            "the first response chunk from model '%s' via provider '%s' contains an ideograph. "
            "Skipping this provider.",
            provider_model,
            provider_name,
        )
    return None, behavior_detail


_BUDGET_EXHAUSTED_DETAIL = "Request budget is exhausted."
_BUDGET_EXHAUSTED_CODE = "budget_exhausted"


def _apply_chat_reservation_resize(
    request: Request,
    owner: ChatTerminalOwner,
    *,
    estimate_usd: float,
    minimum_usd: float,
) -> None:
    """Resize the chat budget hold; a shortfall rejects the whole request."""
    try:
        owner.resize_reservation(estimate_usd=estimate_usd, minimum_usd=minimum_usd)
    except AccountingError as exc:
        if exc.code is not AccountingErrorCode.BUDGET_EXHAUSTED:
            raise
        record_request_rejection(
            request,
            status_code=429,
            reason=_BUDGET_EXHAUSTED_DETAIL,
            category=_BUDGET_EXHAUSTED_CODE,
        )
        raise HTTPException(
            429,
            detail={"message": _BUDGET_EXHAUSTED_DETAIL, "code": _BUDGET_EXHAUSTED_CODE},
        ) from None


async def _cached_prompt_token_estimate(
    request: Request,
    request_body_json: Mapping[str, Any],
    model: str | None,
) -> int:
    """Estimate prompt tokens once per (body, model) for this request."""
    # Tokenize once per (body, model): nested dispatches may pass a new body and
    # the encoding depends on the attempt model.
    cached = getattr(request.state, "llmgateway_budget_prompt_tokens", None)
    if (
        isinstance(cached, tuple)
        and cached[0] is request_body_json
        and cached[1] == model
    ):
        return cached[2]
    prompt_tokens = await anyio.to_thread.run_sync(
        estimate_prompt_tokens, request_body_json, model
    )
    request.state.llmgateway_budget_prompt_tokens = (
        request_body_json,
        model,
        prompt_tokens,
    )
    return prompt_tokens


async def _resize_reservation_for_attempt(
    request: Request,
    *,
    payload: Mapping[str, Any],
    request_body_json: Mapping[str, Any],
    provider: str | None,
    model: str | None,
    cost_rate_registry: Mapping[tuple[str, str], ModelCostRates] | None,
) -> None:
    """Re-target the chat budget hold to the priced cost of one upstream attempt."""
    owner = get_chat_reservation_owner(request)
    if owner is None or owner.api_key_id is None:
        return
    prompt_tokens = await _cached_prompt_token_estimate(request, request_body_json, model)
    ledger = request.app.state.services.usd_budget_ledger
    rates = (
        cost_rate_registry.get((provider, model))
        if isinstance(cost_rate_registry, Mapping)
        else None
    )
    estimate, minimum = estimate_attempt_reservation_usd(
        prompt_tokens=prompt_tokens,
        payload=payload,
        rates=rates if isinstance(rates, ModelCostRates) else None,
        ceiling_usd=ledger.default_estimate_usd,
        floor_usd=ledger.admission_floor_usd,
    )
    _apply_chat_reservation_resize(
        request, owner, estimate_usd=estimate, minimum_usd=minimum
    )


def _resize_reservation_to_ceiling(request: Request) -> None:
    """Hold the full per-request ceiling (Fusion members bypass per-attempt resize)."""
    owner = get_chat_reservation_owner(request)
    if owner is None or owner.api_key_id is None:
        return
    ledger = request.app.state.services.usd_budget_ledger
    _apply_chat_reservation_resize(
        request,
        owner,
        estimate_usd=ledger.default_estimate_usd,
        minimum_usd=ledger.admission_floor_usd,
    )


def _extract_retry_after(error_detail: object) -> float | None:
    """Return the ``retry_after`` metadata from a ``RequestErrorDetail`` error, if any."""
    retry_after = getattr(error_detail, "retry_after", None)
    if retry_after is None:
        return None
    try:
        retry_after_seconds = float(retry_after)
    except (TypeError, ValueError):
        return None
    if retry_after_seconds < 0:
        return None
    return retry_after_seconds


def _extract_retry_after_for_cooldown(error_detail: object) -> float | None:
    """Return the raw (pre-clamp) upstream Retry-After hint for cooldown scheduling.

    Unlike :func:`_extract_retry_after` (used for the retry sleep, and clamped
    to :data:`MAX_RETRY_AFTER_SECONDS`), cooldown scheduling needs the
    provider's actual hint uncapped, since a rolling-quota reset can be far
    longer than the retry-sleep ceiling.
    """
    retry_after_uncapped = getattr(error_detail, "retry_after_uncapped", None)
    if retry_after_uncapped is None:
        return None
    try:
        retry_after_seconds = float(retry_after_uncapped)
    except (TypeError, ValueError):
        return None
    if retry_after_seconds < 0:
        return None
    return retry_after_seconds


def _compute_retry_sleep_seconds(retry_delay: float, error_detail: object) -> float:
    """Resolve the effective sleep time before the next retry attempt.

    Preference order:
      1. Upstream ``Retry-After`` hint (clamped to :data:`MAX_RETRY_AFTER_SECONDS`);
         honored verbatim — no jitter — so we cooperate with provider-side rate limits.
      2. Configured ``retry_delay`` with +/-25% jitter to avoid thundering-herd
         retries when many requests race the same outage.
      3. ``0`` to indicate no sleep.
    """
    retry_after = _extract_retry_after(error_detail)
    if retry_after is not None and retry_after > 0:
        return min(retry_after, MAX_RETRY_AFTER_SECONDS)

    if retry_delay > 0:
        jittered = retry_delay * random.uniform(0.75, 1.25)
        return max(0.0, min(jittered, MAX_RETRY_AFTER_SECONDS))

    return 0.0


async def _sleep_unless_client_disconnected(
    request: Request, seconds: float, *, sleep: Callable[[float], Awaitable[object]]
) -> bool:
    """Sleep ``seconds`` in poll-sized slices; return ``True`` once the client is gone.

    The remaining time is tracked from the requested slices, not a wall clock,
    so an instant test double for ``sleep`` still terminates.
    """
    remaining = seconds
    while remaining > 0:
        if await request.is_disconnected():
            return True
        step = min(remaining, CLIENT_DISCONNECT_POLL_SECONDS)
        await sleep(step)
        remaining -= step
    return await request.is_disconnected()


def _build_attempt_trail(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build a client-safe attempt trail, anonymizing upstream key fingerprints.

    The first fingerprint seen (across the whole request, in attempt order)
    becomes ``"key1"``, the next distinct fingerprint becomes ``"key2"``, and
    so on; repeats of an already-seen fingerprint reuse its label. The raw
    ``upstream_key_fingerprint`` never appears in the returned trail.
    """
    key_labels: dict[object, str] = {}
    trail: list[dict[str, Any]] = []
    for attempt in attempts:
        fingerprint = attempt.get("upstream_key_fingerprint")
        label = key_labels.get(fingerprint)
        if label is None:
            label = f"key{len(key_labels) + 1}"
            key_labels[fingerprint] = label
        trail.append(
            {
                "provider": attempt.get("provider"),
                "model": attempt.get("model"),
                "key": label,
                "error_class": attempt.get("error_class"),
                "http_status": attempt.get("http_status"),
            }
        )
    return trail


def _min_retry_after_seconds(
    attempts: list[dict[str, Any]],
    upstream_routing_state: UpstreamRoutingState,
) -> int | None:
    """Return the minimum active cooldown remaining across attempted upstreams.

    Queries :meth:`UpstreamRoutingState.cooldown_remaining_seconds` for every
    unique ``(provider, model, upstream_key_fingerprint)`` combination that
    was actually attempted, and returns the smallest remaining cooldown
    rounded up to whole seconds (minimum 1, ceiling 86400s), matching the
    escalation-ladder cooldowns that can run up to 24h. Returns ``None`` when
    none of the attempted upstreams currently has an active cooldown, so
    callers must not clamp this to the retry-sleep ceiling
    (``MAX_RETRY_AFTER_SECONDS``): a truncated ETA would understate an
    escalated cooldown and mislead the client.
    """
    unique_refs = {
        (attempt.get("provider"), attempt.get("model"), attempt.get("upstream_key_fingerprint"))
        for attempt in attempts
        if attempt.get("provider") and attempt.get("model") and attempt.get("upstream_key_fingerprint")
    }
    remaining_candidates = [
        remaining
        for provider, model, fingerprint in unique_refs
        if (remaining := upstream_routing_state.cooldown_remaining_seconds(provider, model, fingerprint))
        is not None
    ]
    if not remaining_candidates:
        return None
    return min(86400, max(1, math.ceil(min(remaining_candidates))))


def _min_circuit_retry_after_seconds(
    attempts: list[dict[str, Any]],
    upstream_routing_state: UpstreamRoutingState,
) -> int | None:
    """Smallest time until a provider skipped by its circuit breaker may be probed.

    Only providers that were actually skipped this request are looked at, so
    chains without a breaker never touch the breaker state. When every key the
    request tried on such a provider is cooling down longer than the breaker,
    the provider is not usable before the shortest of those cooldowns.
    """
    skipped_providers = {
        attempt["provider"]
        for attempt in attempts
        if attempt.get("error_class") == "circuit_open" and attempt.get("provider")
    }
    remaining_candidates: list[float] = []
    for provider in skipped_providers:
        remaining = upstream_routing_state.circuit_remaining_seconds(provider)
        if remaining is None:
            continue
        key_cooldowns = [
            upstream_routing_state.cooldown_remaining_seconds(provider, model, fingerprint)
            for model, fingerprint in {
                (attempt.get("model"), attempt.get("upstream_key_fingerprint"))
                for attempt in attempts
                if attempt.get("provider") == provider
                and attempt.get("model")
                and attempt.get("upstream_key_fingerprint")
            }
        ]
        if key_cooldowns and all(cooldown is not None for cooldown in key_cooldowns):
            remaining = max(remaining, min(key_cooldowns))
        remaining_candidates.append(remaining)
    if not remaining_candidates:
        return None
    return min(86400, max(1, math.ceil(min(remaining_candidates))))


def _resolve_direct_provider(request: Request, providers_config: dict) -> str | None:
    """Return the provider pinned on this request by header, or ``None``.

    ``X-LLMGateway-Provider`` addresses one provider model directly: the model
    id in the body belongs to that provider, so gateway model policy,
    Fusion/Router rules and fallback chains are all skipped and a failure is
    reported as-is instead of being retried elsewhere. Bypassing routing is an
    admin capability, so the header is rejected for every non-master key.
    """
    provider_name = (request.headers.get(DIRECT_PROVIDER_HEADER) or "").strip()
    if not provider_name:
        return None
    if getattr(request.state, "api_key_role", None) != ROLE_MASTER:
        raise HTTPException(
            status_code=403,
            detail=f"{DIRECT_PROVIDER_HEADER} is reserved for the master API key",
        )
    if provider_name not in providers_config:
        raise HTTPException(
            status_code=404,
            detail=f"Provider '{provider_name}' is not defined in providers.json",
        )
    return provider_name


def _local_stream_observation_http_error(
    error: LocalStreamObservationError,
) -> HTTPException:
    logging.error(
        "Local stream observation unavailable reason=%s",
        error.reason_code,
    )
    return HTTPException(
        status_code=503,
        detail="Local stream observation is unavailable.",
    )


async def dispatch_chat_request(
    request: Request,
    request_body_json: dict,
    *,
    enforce_model_access: bool = True,
    accounting_handoff: ChatTerminalHandoff | None = None,
    attempt_model_fallback_rule_hook: object,
    logging_hook: object,
    dispatch_chat_request_hook: Callable[..., Awaitable[Any]],
):
    _attempt_model_fallback_rule = attempt_model_fallback_rule_hook
    logging = logging_hook
    services = cast("AppServices", request.app.state.services)
    runtime_snapshot = cast("RuntimeSnapshot", request.state.runtime_snapshot)
    config_loader_instance = runtime_snapshot.config_loader
    http_client = services.http_client

    providers_config = config_loader_instance.providers_config
    fallback_rules = config_loader_instance.fallback_rules

    # Reuse the middleware request_id so active and completed usage rows correlate.
    request_id = (
        getattr(request.state, "llmgateway_request_id", None)
        or getattr(request.state, "llmgateway_active_request_id", None)
        or str(uuid4())
    )
    request.state.llmgateway_request_id = request_id

    fallback_events_db = services.fallback_events_db

    requested_model = request_body_json.get("model")
    is_streaming = request_body_json.get("stream", False)

    if not requested_model:
        raise HTTPException(status_code=400, detail="Missing 'model' in request body")

    if enforce_model_access:
        enforce_virtual_key_access(request, requested_model)

    direct_provider = _resolve_direct_provider(request, providers_config)

    if direct_provider:
        # The model id belongs to the provider, not to the gateway, so no
        # gateway-side name policy applies to it.
        model_resolution = None
        routing_model = requested_model
    else:
        try:
            model_resolution = resolve_model_name(
                requested_model,
                getattr(config_loader_instance, "model_rules", None),
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        routing_model = model_resolution.effective_model
        if model_resolution.changed:
            logging.info(
                "Model policy resolved requested model '%s' to routing model '%s' via %s.",
                requested_model,
                routing_model,
                model_resolution.matched_rule,
            )

    if logging.getLogger().isEnabledFor(logging.DEBUG):
        payload_to_log = redact_payload_for_log(request_body_json)
        logging.debug(
            "/v1/chat/completions: Request for model '%s'. Payload: %s",
            payload_to_log.get("model", requested_model),
            payload_to_log,
        )

    # Only set if not already set by a specific controller (like Anthropic)
    if not getattr(request.state, "llmgateway_gateway_model", None):
        request.state.llmgateway_gateway_model = requested_model

    # Always ensure operation is set
    if not getattr(request.state, "llmgateway_operation", None):
        request.state.llmgateway_operation = "chat"
    update_active_request(
        request,
        gateway_model=requested_model,
        operation=getattr(request.state, "llmgateway_operation", "chat"),
    )

    fusion_rules = getattr(config_loader_instance, "fusion_rules", None)
    fusion_config = (
        fusion_rules.get(routing_model)
        if isinstance(fusion_rules, dict) and not direct_provider
        else None
    )
    if fusion_config is not None:
        if request.headers.get("x-llmgateway-fusion"):
            raise HTTPException(status_code=400, detail="Nested Fusion calls are not allowed.")
        if is_streaming:
            raise HTTPException(status_code=400, detail="Fusion models do not support streaming responses.")
        fusion_service = runtime_snapshot.fusion_service
        proxy_http_clients = runtime_snapshot.proxy_http_clients

        async def _produce_fusion_response() -> dict:
            if accounting_handoff is not None:
                observed = await fusion_service.run_observed(
                    request=request,
                    gateway_model_name=routing_model,
                    fusion_config=fusion_config,
                    request_body=request_body_json,
                    http_client=http_client,
                    proxy_http_clients=proxy_http_clients,
                )
                if not isinstance(observed, ObservedChatResponse):
                    raise AccountingValidationError
                accounting_handoff.publish(observed.observation)
                return observed.response
            return await fusion_service.run(
                request=request,
                gateway_model_name=routing_model,
                fusion_config=fusion_config,
                request_body=request_body_json,
                http_client=http_client,
                proxy_http_clients=proxy_http_clients,
            )

        _resize_reservation_to_ceiling(request)
        if fusion_keepalive.fusion_response_should_keepalive(request):
            return fusion_keepalive.FusionKeepaliveJsonResponse(
                request,
                _produce_fusion_response,
                interval_seconds=fusion_keepalive.FUSION_KEEPALIVE_INTERVAL_SECONDS,
            )
        return await _produce_fusion_response()

    router_rules = getattr(config_loader_instance, "router_rules", None)
    router_config = (
        router_rules.get(routing_model)
        if isinstance(router_rules, dict) and not direct_provider
        else None
    )
    if router_config is not None:
        router_service = runtime_snapshot.router_model_service
        if is_streaming:
            return await router_service.run_stream(
                request=request,
                gateway_model_name=routing_model,
                router_config=router_config,
                request_body=request_body_json,
                dispatch=dispatch_chat_request_hook,
                accounting_handoff=accounting_handoff,
            )
        if accounting_handoff is not None:
            observed = await router_service.run_observed(
                request=request,
                gateway_model_name=routing_model,
                router_config=router_config,
                request_body=request_body_json,
                dispatch=dispatch_chat_request_hook,
            )
            if not isinstance(observed, ObservedChatResponse):
                raise AccountingValidationError
            accounting_handoff.publish(observed.observation)
            return observed.response
        return await router_service.run(
            request=request,
            gateway_model_name=routing_model,
            router_config=router_config,
            request_body=request_body_json,
            dispatch=dispatch_chat_request_hook,
        )

    model_config = None if direct_provider else fallback_rules.get(routing_model)
    context_overflow_fallback = None
    strip_think_tags = False
    tool_call_rescue = False
    validate_response_schema = False
    max_total_attempts: int | None = None
    dynamic_penalty_enabled = False
    strategy = "ordered"
    # Set only under strategy=lkgp (Router and direct requests stay "ordered").
    lkgp_memory_key: tuple[str, str] | None = None
    if direct_provider:
        # Runtime marker (not a schema field): the master key's direct request
        # ignores the provider circuit breaker and does not feed it either.
        model_fallbacks_sequence = [
            {"provider": direct_provider, "model": requested_model, "bypass_circuit_breaker": True}
        ]
        rotate_models = False
        logging.info(
            "Direct provider request: model '%s' is sent to provider '%s' without any fallback chain.",
            requested_model,
            direct_provider,
        )
    elif not model_config:
        if model_resolution.changed:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Model '{requested_model}' resolved to '{routing_model}', "
                    "but no routing rule is configured for the resolved model."
                ),
            )
        logging.warning(f"No specific fallback sequence found for model '{requested_model}'. Using '{settings.fallback_provider}' fallback provider.")

        model_fallbacks_sequence = [{"provider": settings.fallback_provider, "model": requested_model}]
        rotate_models = False
        logging.info(f"Using fallback provider: {settings.fallback_provider}")
    else:
        model_fallbacks_sequence = model_config["fallback_models"]
        rotate_models = model_config["rotate_models"]
        context_overflow_fallback = model_config.get("context_overflow_fallback")
        strip_think_tags = bool(model_config.get("strip_think_tags", False))
        tool_call_rescue = bool(model_config.get("tool_call_rescue", False))
        validate_response_schema = bool(model_config.get("validate_response_schema", False))
        max_total_attempts = model_config.get("max_total_attempts")
        dynamic_penalty_enabled = bool(model_config.get("dynamic_penalty", False))
        strategy = model_config.get("strategy", "ordered")
        logging.info(f"Found routing rule for model '{requested_model}'. Provider sequence length: {len(model_fallbacks_sequence)}")
        logging.info(f"Model rotation is {'enabled' if rotate_models else 'disabled'} for model '{requested_model}'")
        if context_overflow_fallback:
            logging.info("Special context overflow fallback is configured for model '%s'.", requested_model)
        if strip_think_tags:
            logging.info("Literal <think> tag stripping is enabled for gateway model '%s'.", requested_model)
        if tool_call_rescue:
            logging.info("Tool-call rescue is enabled for gateway model '%s'.", requested_model)
        if validate_response_schema:
            logging.info("Response JSON schema validation is enabled for gateway model '%s'.", requested_model)
        if dynamic_penalty_enabled:
            logging.info("Dynamic upstream penalty ordering is enabled for gateway model '%s'.", requested_model)

    forced_owner_model = getattr(request.state, "llmgateway_forced_fallback_owner_model", None)
    forced_start_index = getattr(request.state, "llmgateway_forced_fallback_start_index", None)
    forced_chain = bool(model_config and forced_owner_model == routing_model and isinstance(forced_start_index, int))
    if forced_chain:
        if forced_start_index < 0 or forced_start_index >= len(model_fallbacks_sequence):
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Invalid forced fallback start index {forced_start_index} "
                    f"for model '{routing_model}'."
                ),
            )
        model_fallbacks_sequence = model_fallbacks_sequence[forced_start_index:]
        rotate_models = False
        # The router chose the start entry, so the chain keeps its config order.
        strategy = "ordered"
        logging.info(
            "Router selected fallback entry %s for model '%s'; starting chain from that entry.",
            forced_start_index,
            routing_model,
        )

    compress_tool_results = bool(model_config.get("compress_tool_results", False)) if model_config else False
    if compress_tool_results:
        from llm_gateway_core.services.token_compression import compress_messages
        _rtk_stats = compress_messages(request_body_json, enabled=True)
        if _rtk_stats is not None:
            request.state.llmgateway_compression_stats = _rtk_stats
        marked_messages = getattr(request.state, "llmgateway_cache_marked_messages", None)
        if isinstance(marked_messages, tuple) and marked_messages[0] is request_body_json.get("messages"):
            # Keep the prompt_cache=auto copy in step with the compressed body.
            compress_messages({"messages": marked_messages[1]}, enabled=True)

    if strategy != "ordered":
        if strategy == "lkgp":
            lkgp_memory_key = (_auth_scope_for_request(request), routing_model)
        prompt_tokens = None
        if strategy == "cheapest":
            prompt_tokens = await _cached_prompt_token_estimate(
                request, request_body_json, model_fallbacks_sequence[0].get("model")
            )
        try:
            model_fallbacks_sequence = order_by_strategy(
                model_fallbacks_sequence,
                strategy,
                is_streaming=is_streaming,
                latency_stats=services.upstream_latency_stats,
                providers_config=providers_config,
                cost_rate_registry=runtime_snapshot.cost_rate_registry,
                request_body=request_body_json,
                prompt_tokens=prompt_tokens,
                routing_state=services.upstream_routing_state,
                memory_key=lkgp_memory_key,
            )
        except StrategyPriceMissingError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from None

    # Stable sort: the penalty wins, the strategy order decides equal penalties.
    if dynamic_penalty_enabled and not forced_chain:
        model_fallbacks_sequence = services.upstream_routing_state.order_rules_by_penalty(
            list(model_fallbacks_sequence),
            providers_config,
        )

    model_fallbacks_sequence = [
        {
            **model_fallback_rule,
            "dynamic_penalty_enabled": dynamic_penalty_enabled,
            "tool_call_rescue": tool_call_rescue,
            "validate_response_schema": validate_response_schema,
        }
        for model_fallback_rule in model_fallbacks_sequence
    ]
    if context_overflow_fallback:
        context_overflow_fallback = {
            **context_overflow_fallback,
            "dynamic_penalty_enabled": dynamic_penalty_enabled,
            "tool_call_rescue": tool_call_rescue,
            "validate_response_schema": validate_response_schema,
        }
    if validate_response_schema:
        # Reject a broken schema before any upstream attempt or budget use.
        try:
            await response_validator_for_request_async(request_body_json)
        except InvalidResponseSchemaError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid response_format JSON schema: {exc}",
            ) from None

    rotation_scope = _rotation_scope_for_request(request)

    start_index = 0
    if rotate_models and len(model_fallbacks_sequence) > 1:
        start_index = await _require_model_rotation_db(request).get_next_model_index(
            api_key=rotation_scope,
            gateway_model=requested_model,
            total_models=len(model_fallbacks_sequence),
        )
        logging.info(f"Model rotation: Starting with model index {start_index} for '{requested_model}'")

    if rotate_models and len(model_fallbacks_sequence) > 1:
        # Guard against hot-reload racing with rotation: the sequence captured here is a
        # local snapshot, but `get_next_model_index` uses its own `total_models`. If the
        # on-disk config was reloaded between both calls, `start_index` might exceed
        # `len(model_fallbacks_sequence)` and produce an empty reorder (users would see
        # "No providers were attempted"). Normalize against the local snapshot length.
        sequence_length = len(model_fallbacks_sequence)
        normalized_start_index = start_index % sequence_length
        if normalized_start_index != start_index:
            logging.warning(
                "Model rotation: start_index %s exceeds local sequence length %s (likely hot-reload race); "
                "normalizing to %s for '%s'.",
                start_index,
                sequence_length,
                normalized_start_index,
                requested_model,
            )
        start_index = normalized_start_index
        reordered_sequence = model_fallbacks_sequence[start_index:] + model_fallbacks_sequence[:start_index]
        model_fallbacks_sequence = reordered_sequence

    if model_fallbacks_sequence:
        model_fallbacks_sequence, capability_rejections = filter_capable_candidates(
            model_fallbacks_sequence,
            request_body_json,
            gateway_model=requested_model,
        )
        if not model_fallbacks_sequence:
            raise HTTPException(
                422,
                detail={
                    "message": (
                        f"No fallback candidate for gateway model '{requested_model}' "
                        "supports this request (vision/tools/context window)."
                    ),
                    "code": NO_CAPABLE_MODEL_ERROR_CODE,
                    "gateway_model": requested_model,
                    "candidates": [
                        {
                            "provider": rejection.provider,
                            "model": rejection.model,
                            "reason": rejection.reason,
                        }
                        for rejection in capability_rejections
                    ],
                },
            )

    no_attempt_detail = "No providers were attempted."
    last_error_detail: Any = no_attempt_detail
    # A breaker skip must not overwrite the real upstream error of an earlier
    # rule; it is reported only when nothing else was attempted.
    circuit_skip_detail: object | None = None
    context_overflow_fallback_attempted = False
    attempt_number = 1
    for model_fallback_rule in model_fallbacks_sequence:
        skipped_providers = getattr(request.state, "llmgateway_ideograph_skip_providers", None)
        rule_provider = model_fallback_rule.get("provider")
        if (
            isinstance(skipped_providers, set)
            and isinstance(rule_provider, str)
            and rule_provider in skipped_providers
        ):
            logging.warning(
                "Skipping provider '%s' for model '%s': provider setting "
                "switch_on_leading_ideograph already matched.",
                rule_provider,
                requested_model,
            )
            continue
        if max_total_attempts is not None and attempt_number > max_total_attempts:
            logging.warning(
                "Chain-wide attempt budget (%s) exhausted for model '%s'; "
                "skipping remaining fallback models.",
                max_total_attempts,
                requested_model,
            )
            break

        try:
            response_data, error_detail, attempt_number = await _attempt_model_fallback_rule(
                request,
                http_client,
                providers_config,
                requested_model,
                request_body_json,
                model_fallback_rule,
                is_streaming,
                fallback_events_db=fallback_events_db,
                request_id=request_id,
                attempt_number_start=attempt_number,
                total_attempts_budget=max_total_attempts,
                stop_after_context_overflow=bool(
                    context_overflow_fallback and not context_overflow_fallback_attempted
                ),
                stop_on_client_disconnect=True,
                proxy_http_clients=runtime_snapshot.proxy_http_clients,
                upstream_routing_state=services.upstream_routing_state,
                chat_accounting_handoff=accounting_handoff,
                cost_rate_registry=runtime_snapshot.cost_rate_registry,
                stream_observation_capacity=services.stream_observation_capacity,
                stream_event_max_bytes=services.stream_event_max_bytes,
                latency_stats=services.upstream_latency_stats,
            )
        except LocalStreamObservationError as exc:
            raise _local_stream_observation_http_error(exc) from None
        except InvalidResponseSchemaError as exc:
            # Raised by a pool-level flag or a reference that fails only at validation.
            raise HTTPException(
                status_code=400,
                detail=f"Invalid response_format JSON schema: {exc}",
            ) from None

        if response_data and error_detail is None:
            final_response = _finalize_chat_success_response(
                response_data,
                requested_model,
                request_body_json,
                strip_think_tags=strip_think_tags,
                tool_call_rescue=tool_call_rescue,
                is_anthropic_raw=bool(
                    getattr(request.state, "llmgateway_response_is_anthropic_raw", False)
                ),
                is_anthropic_provider=bool(
                    getattr(request.state, "llmgateway_response_is_anthropic_provider", False)
                ),
            )
            if lkgp_memory_key is not None:
                remember = partial(
                    services.upstream_routing_state.remember_last_good_target,
                    lkgp_memory_key, model_fallback_rule.get("provider"), model_fallback_rule.get("model"),
                )
                if isinstance(response_data, StreamingResponse):
                    response_data.llmgateway_on_success = remember
                    if getattr(response_data, "llmgateway_stream_succeeded", False):
                        remember()
                else:
                    remember()
            return final_response

        if is_circuit_open_reason(error_detail):
            circuit_skip_detail = error_detail
        else:
            last_error_detail = error_detail or last_error_detail

        if (
            context_overflow_fallback
            and not context_overflow_fallback_attempted
            and _is_context_overflow_error(last_error_detail)
        ):
            context_overflow_fallback_attempted = True
            logging.warning(
                "Context overflow detected for model '%s'. Switching current request to the dedicated context overflow fallback.",
                requested_model,
            )
            try:
                context_response, context_error_detail, attempt_number = await _attempt_model_fallback_rule(
                    request,
                    http_client,
                    providers_config,
                    requested_model,
                    request_body_json,
                    context_overflow_fallback,
                    is_streaming,
                    attempt_label="context overflow fallback model",
                    fallback_events_db=fallback_events_db,
                    request_id=request_id,
                    attempt_number_start=attempt_number,
                    total_attempts_budget=max_total_attempts,
                    stop_on_client_disconnect=True,
                    proxy_http_clients=runtime_snapshot.proxy_http_clients,
                    upstream_routing_state=services.upstream_routing_state,
                    chat_accounting_handoff=accounting_handoff,
                    cost_rate_registry=runtime_snapshot.cost_rate_registry,
                    stream_observation_capacity=services.stream_observation_capacity,
                    stream_event_max_bytes=services.stream_event_max_bytes,
                    latency_stats=services.upstream_latency_stats,
                )
            except LocalStreamObservationError as exc:
                raise _local_stream_observation_http_error(exc) from None
            except InvalidResponseSchemaError as exc:
                # Raised by a pool-level flag or a reference that fails only at validation.
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid response_format JSON schema: {exc}",
                ) from None
            if context_response and context_error_detail is None:
                return _finalize_chat_success_response(
                    context_response,
                    requested_model,
                    request_body_json,
                    strip_think_tags=strip_think_tags,
                    tool_call_rescue=tool_call_rescue,
                    is_anthropic_raw=bool(
                        getattr(request.state, "llmgateway_response_is_anthropic_raw", False)
                    ),
                    is_anthropic_provider=bool(
                        getattr(request.state, "llmgateway_response_is_anthropic_provider", False)
                    ),
                )

            if context_error_detail:
                if is_circuit_open_reason(context_error_detail):
                    circuit_skip_detail = context_error_detail
                else:
                    last_error_detail = context_error_detail

    if circuit_skip_detail is not None and last_error_detail is no_attempt_detail:
        last_error_detail = circuit_skip_detail
    logging.error(f"All providers failed for model '{requested_model}'. Last error: {last_error_detail}")
    attempts = getattr(request.state, "llmgateway_fallback_attempts", None)
    if not isinstance(attempts, list):
        attempts = []
    extra_payload: dict[str, Any] = {"attempts": _build_attempt_trail(attempts)}
    circuit_skipped_providers = {
        attempt.get("provider") for attempt in attempts if attempt.get("error_class") == "circuit_open"
    }
    # Keys of a breaker-skipped provider are timed by the breaker helper below:
    # their own cooldown alone would understate when the provider is usable.
    retry_after_seconds = _min_retry_after_seconds(
        [attempt for attempt in attempts if attempt.get("provider") not in circuit_skipped_providers],
        services.upstream_routing_state,
    )
    circuit_retry_after_seconds = _min_circuit_retry_after_seconds(attempts, services.upstream_routing_state)
    if circuit_retry_after_seconds is not None:
        retry_after_seconds = (
            circuit_retry_after_seconds
            if retry_after_seconds is None
            else min(retry_after_seconds, circuit_retry_after_seconds)
        )
    exhaustion_headers: dict[str, str] | None = None
    if retry_after_seconds is not None:
        extra_payload["retry_after_seconds"] = retry_after_seconds
        exhaustion_headers = {"Retry-After": str(retry_after_seconds)}
    raise StructuredHTTPException(
        503,
        f"All configured providers failed for model '{requested_model}'. "
        f"Last error: {redact_provider_error_text(last_error_detail)}",
        extra_payload=extra_payload,
        headers=exhaustion_headers,
    )
