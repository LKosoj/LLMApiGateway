"""One fallback-rule attempt: a provider+model call with local retries.

``attempt_model_fallback_rule`` builds the immutable inputs and runs a
``FallbackAttempt``. Its collaborators arrive as hooks from
``chat.entrypoints`` (the test patch seam); module-level helpers stay in
``chat.dispatch``, which never imports this module.
"""

import time
from collections.abc import Mapping

import anyio
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from ..config.loader import ANTHROPIC_API_VERSION
from ..config.settings import settings
from ..db.fallback_events_db import FallbackEventsDB
from ..services.accounting import AccountingValidationError
from ..services.active_requests import update_active_request
from ..services.error_classifier import (
    _build_fallback_error_message,
    _is_context_overflow_error,
    _log_failed_attempt_warning,
    _normalize_provider_attempt_payload,
    clamp_completion_limit,
    downgrade_forced_tool_choice,
    has_forced_tool_choice,
    is_circuit_breaker_failure,
    is_forced_tool_choice_unsupported_error,
    parse_completion_token_cap_from_error,
)
from ..services.chat_accounting import build_direct_chat_terminal_observation
from ..services.operation_accounting import rejected_token_component
from ..services.payload_transform import apply_payload_transforms
from ..services.prompt_cache_markers import (
    PROMPT_CACHE_MIN_PROMPT_TOKENS,
    apply_prompt_cache_markers,
    has_client_cache_markers,
    prompt_cache_dialect,
    remove_cache_markers,
    resolve_prompt_cache_mode,
)
from ..services.ratelimit_headers import parse_ratelimit_headers
from ..services.response_schema_validation import (
    RESPONSE_SCHEMA_LIMITER,
    RESPONSE_SCHEMA_STREAM_MAX_BYTES,
    InvalidResponseSchemaError,
    extract_non_stream_response_text,
    response_validator_for_request_async,
    validate_response_text,
)
from ..services.request_handler import (
    attach_streaming_response_close_callback,
    RequestErrorDetail,
    SECURITY_HEADER_NAMES,
    normalize_retry_settings,
)
from ..services.stream_observation import STREAM_EVENT_MAX_BYTES, StreamObservationCapacity
from ..services.upstream_latency_stats import UpstreamLatencyStats
from ..services.upstream_routing_state import (
    CircuitBreakerSettings,
    SelectedUpstreamKey,
    UpstreamConcurrencyLease,
    UpstreamQuotaLimits,
    UpstreamRoutingState,
    is_circuit_open_reason,
    upstream_limits_for_model,
)
from ..utils.log_redaction import safe_exception_type_name
from ..utils.usage_tracking import (
    ModelCostRates,
    estimate_prompt_tokens,
    extract_request_x_title,
)
from .accounting import (
    ChatStreamDialect,
    ChatTerminalHandoff,
)
from .dialects import (
    ANTHROPIC_DEFAULT_MAX_TOKENS,
    _anthropic_response_to_openai,
    _openai_request_to_anthropic_payload,
)
from .key_routing import (
    _affinity_scope_for_request,
    _provider_key_routing_affinity_enabled,
    _provider_key_routing_affinity_header,
    _provider_key_routing_affinity_ttl,
    _provider_key_routing_strategy,
    _upstream_key_candidates_for_provider,
)
from .model_behavior import (
    ModelBehaviorFailureDetail,
    describe_degenerate_response,
    detect_degenerate_non_stream_response,
    detect_upstream_provider_error_non_stream,
)
from .responses_upstream import (
    chat_request_to_responses,
    collect_responses_stream_to_chat,
    responses_response_to_chat,
    responses_stream_to_chat,
)
from .streaming import (
    _DirectChatStreamObservationBuilder,
    _anthropic_stream_to_openai,
    buffer_stream_for_validation,
    detect_upstream_provider_error_stream,
)

from .dispatch import (
    CLIENT_CLOSED_REQUEST_STATUS_CODE,
    NON_RETRYABLE_STATUS_CODES,
    RETRY_AFTER_SKIP_THRESHOLD_SECONDS,
    _PROVIDER_TEXT_SKIP_BEHAVIORS,
    _apply_leading_ideograph_check,
    _apply_tool_call_rescue,
    _compute_retry_sleep_seconds,
    _extract_retry_after,
    _extract_retry_after_for_cooldown,
    _is_temporary_model_failure,
    _remember_ideograph_provider_skip,
    _request_has_tools,
    _cached_prompt_token_estimate,
    _resize_reservation_for_attempt,
    _sleep_unless_client_disconnected,
)


@dataclass(frozen=True, slots=True)
class AttemptHooks:
    """Collaborators of one rule attempt, injected by ``chat.entrypoints``.

    They are the test patch seam, so the attempt code reaches them only
    through this object and never through same-named module globals.
    """

    make_llm_request: Any
    asyncio: Any
    logging: Any
    classify_error: Any
    resolve_provider_auth_material: Any


AttemptAction = Literal["success", "return_error", "no_retry", "retry_immediately", "failed"]
AttemptResult = tuple[object | None, Any, int]
# How a retry round ended when it did not produce the final result.
_RoundOutcome = Literal["retry_immediately", "wait", "stop"]


@dataclass(frozen=True, slots=True)
class AttemptContext:
    """Inputs of one rule attempt, fixed before any upstream work starts."""

    request: Request
    http_client: object
    providers_config: dict
    requested_model: str
    request_body_json: dict
    model_fallback_rule: dict
    is_streaming: bool
    attempt_label: str
    provider_name: Any
    provider_model: Any
    retry_count: int
    retry_delay: float
    subproviders_ordering: Any
    upstream_routing_state: UpstreamRoutingState
    fallback_events_db: FallbackEventsDB | None
    request_id: str | None
    total_attempts_budget: int | None
    stop_after_context_overflow: bool
    stop_on_client_disconnect: bool
    chat_accounting_handoff: ChatTerminalHandoff | None
    cost_rate_registry: Mapping[tuple[str, str], ModelCostRates] | None
    stream_observation_capacity: StreamObservationCapacity | None
    stream_event_max_bytes: int | None
    x_title: Any
    latency_stats: UpstreamLatencyStats | None = None


@dataclass(frozen=True, slots=True)
class AttemptTarget:
    """Provider-derived facts of the attempt, resolved once by ``_prepare``."""

    provider_config: Any
    key_candidates: Any
    key_pool_name: Any
    strategy: str
    session_id: str | None
    affinity_scope: str | None
    affinity_ttl_seconds: int
    model_limits: Any
    key_limits: Any
    is_anthropic_provider: bool
    is_responses_provider: bool
    upstream_stream_only: bool
    client_expects_anthropic: bool
    client_expects_responses: bool
    tool_call_rescue_enabled: bool
    request_has_tools_for_rescue: bool
    # Draft 2020-12 validator of the request's response_format schema; set
    # only when the rule enables validate_response_schema.
    response_validator: Any
    target_url: str
    stream_request_kwargs: dict[str, Any]
    # An immediate key switch does not consume a retry: it is capped
    # independently, by the number of available key candidates, so a chain
    # cannot loop key-to-key forever.
    key_switch_budget: int
    # Provider circuit breaker settings; None when the provider has no
    # ``circuit_breaker`` block or the rule bypasses it (direct provider).
    circuit_breaker: CircuitBreakerSettings | None = None


@dataclass(slots=True)
class AttemptState:
    """Everything that changes while the attempt runs."""

    attempt_number: int
    provider_api_key: str | None = None
    upstream_key_fingerprint: Any = None
    auth_material: Any = None
    # Mutated in place on a key switch: every later call reuses this dict.
    headers: dict[str, Any] = field(default_factory=dict)
    # Mutated in place by the forced tool_choice downgrade; never cache it.
    provider_payload_template: dict[str, Any] = field(default_factory=dict)
    anthropic_tool_name_reverse_map: dict[str, str] = field(default_factory=dict)
    last_error_detail: Any = None
    last_attempt_error_detail: object = None
    sweep_retry_after: float | None = None
    key_switches_used: int = 0
    # Like a key switch, downgrading a rejected forced tool_choice retries the
    # same target without consuming a retry -- and only ever once per rule, so
    # an upstream that keeps blaming tool_choice cannot loop here.
    tool_choice_downgrade_used: bool = False
    # Same rule for a rejected output-token limit: one retry per rule, so an
    # upstream that keeps naming a smaller ceiling cannot loop here.
    output_cap_retry_used: bool = False
    # True while this attempt holds the half-open breaker's single probe slot.
    circuit_probe: bool = False
    # Set once an upstream answered this rule with an error: a later breaker
    # skip then reports that error instead of the skip reason.
    upstream_failure_seen: bool = False
    rejected_cost: float | None = None


@dataclass(frozen=True, slots=True)
class _SendResult:
    response: object
    error: object
    upstream_response: object
    attempt_entry: dict[str, Any]
    duration_ms: int


# Errors caused by the request itself say nothing about the model's reliability.
_REQUEST_CAUSED_STATUS_CODES = frozenset({400, 413, 422})


def _counts_against_reliability(error_detail: object | None) -> bool:
    if _is_context_overflow_error(error_detail):
        return False
    # The gateway's own stream probe buffer ran out: the model is not to blame.
    if getattr(error_detail, "behavior_class", None) == "stream_probe_overflow":
        return False
    return getattr(error_detail, "status_code", None) not in _REQUEST_CAUSED_STATUS_CODES


class FallbackAttempt:
    """One provider+model attempt of a fallback rule, with local retries."""

    def __init__(self, context: AttemptContext, hooks: AttemptHooks, *, attempt_number_start: int) -> None:
        self._context = context
        self._hooks = hooks
        self._target: AttemptTarget | None = None
        self._state = AttemptState(attempt_number=attempt_number_start)

    @property
    def target(self) -> AttemptTarget:
        assert self._target is not None
        return self._target

    def _record_event(
        self,
        success: bool,
        error_detail_val: object | None,
        duration_ms: int,
        attempt_payload_for_error: dict | None = None,
        upstream_key_fingerprint: str | None = None,
        advance: bool = True,
    ) -> None:
        ctx = self._context
        if ctx.fallback_events_db and ctx.request_id:
            try:
                ctx.fallback_events_db.insert_event(
                    request_id=ctx.request_id,
                    gateway_model=ctx.requested_model,
                    attempt_number=self._state.attempt_number,
                    provider=ctx.provider_name or "unknown",
                    model=ctx.provider_model or "unknown",
                    success=success,
                    error_type=None if success else self._hooks.classify_error(error_detail_val),
                    error_message=None if success else _build_fallback_error_message(
                        error_detail_val,
                        attempt_payload_for_error,
                        is_streaming=ctx.is_streaming,
                    ),
                    duration_ms=duration_ms,
                    operation=getattr(ctx.request.state, "llmgateway_operation", "chat"),
                    api_key_id=getattr(ctx.request.state, "api_key_id", None),
                    upstream_key_fingerprint=upstream_key_fingerprint,
                    x_title=ctx.x_title,
                    cost_usd=None if success else self._state.rejected_cost,
                )
            except Exception as exc:
                self._hooks.logging.debug("Failed to record fallback event: %s", exc)
        self._state.rejected_cost = None
        if advance:
            self._state.attempt_number += 1

    def _select_upstream_key(self) -> SelectedUpstreamKey:
        ctx = self._context
        target = self.target
        return ctx.upstream_routing_state.select_key_from_candidates(
            ctx.provider_name or "unknown",
            ctx.provider_model or "unknown",
            target.key_candidates,
            limits=target.model_limits,
            key_limits=target.key_limits,
            strategy=target.strategy,
            session_id=target.session_id,
            affinity_scope=target.affinity_scope,
            session_affinity_ttl_seconds=target.affinity_ttl_seconds,
            pool_name=target.key_pool_name,
        )

    def _apply_non_stream_tool_call_rescue(self, response_data: dict) -> ModelBehaviorFailureDetail | None:
        target = self.target
        if not target.tool_call_rescue_enabled or not target.request_has_tools_for_rescue:
            return None
        return _apply_tool_call_rescue(response_data, self._context.request_body_json)

    def _log_schema_failure(self, failure: ModelBehaviorFailureDetail, sub_provider: str | None) -> None:
        ctx = self._context
        self._hooks.logging.warning(
            "Response schema validation failed (%s) for model '%s' via provider '%s'%s: %s",
            failure.behavior_class,
            ctx.provider_model,
            ctx.provider_name,
            f" sub-provider '{sub_provider}'" if sub_provider is not None else "",
            failure,
        )

    async def _validate_schema_text(
        self, text: str | None, *, upstream_response: object, stream_fully_read: bool = False
    ) -> ModelBehaviorFailureDetail | None:
        validator = self.target.response_validator
        if text is None:
            return None
        # Off the event loop; regex timeouts bound each match, the limiter
        # bounds how many worker threads validation may hold at once.
        try:
            return await anyio.to_thread.run_sync(
                validate_response_text, validator, text, limiter=RESPONSE_SCHEMA_LIMITER
            )
        except InvalidResponseSchemaError as exc:
            # The schema broke only now, after the provider was paid: hand the
            # attempt to accounting like any rejected answer. Rejected parts are
            # billed only if a later attempt succeeds; this 400 does not bill them.
            self._record_rejected_response(upstream_response, exc, stream_fully_read=stream_fully_read)
            raise

    async def _validate_stream_schema(
        self, response_data: StreamingResponse, upstream_response: object
    ) -> tuple[object, ModelBehaviorFailureDetail | None, bool]:
        """Buffer the whole stream and check it; nothing reaches the client before.

        The third item tells whether the upstream stream reached ``[DONE]``,
        so its observed usage is final.
        """
        try:
            buffered, text, error_detail, stream_fully_read = await buffer_stream_for_validation(
                response_data,
                is_anthropic_provider=self.target.is_anthropic_provider,
                max_buffered_bytes=RESPONSE_SCHEMA_STREAM_MAX_BYTES,
                max_event_bytes=self._context.stream_event_max_bytes or STREAM_EVENT_MAX_BYTES,
            )
            if error_detail is None:
                error_detail = await self._validate_schema_text(
                    text, upstream_response=upstream_response, stream_fully_read=stream_fully_read
                )
        except BaseException:
            await self._close_stream_after_postprocess_failure(response_data)
            raise
        if error_detail is not None:
            await self._close_stream_after_postprocess_failure(response_data)
            return None, error_detail, stream_fully_read
        return buffered, None, stream_fully_read

    def _observe_success(self, response_data: object) -> object:
        ctx = self._context
        target = self.target
        provider_name = ctx.provider_name
        provider_model = ctx.provider_model
        cost_rate_registry = ctx.cost_rate_registry
        chat_accounting_handoff = ctx.chat_accounting_handoff
        if chat_accounting_handoff is None:
            return response_data
        if (
            not isinstance(provider_name, str)
            or not isinstance(provider_model, str)
            or not isinstance(cost_rate_registry, Mapping)
        ):
            raise AccountingValidationError
        if ctx.is_streaming:
            ttft_ms = getattr(response_data, "llmgateway_ttft_ms", None)
            if isinstance(ttft_ms, bool) or not isinstance(ttft_ms, int):
                ttft_ms = None
            builder = _DirectChatStreamObservationBuilder(
                dialect=(
                    ChatStreamDialect.RESPONSES
                    if target.client_expects_responses
                    else (
                        ChatStreamDialect.ANTHROPIC
                        if target.client_expects_anthropic
                        else ChatStreamDialect.OPENAI
                    )
                ),
                provider=provider_name,
                model=provider_model,
                cost_rate_registry=cost_rate_registry,
                prompt_tokens_estimator=lambda: estimate_prompt_tokens(
                    ctx.request_body_json,
                    provider_model,
                ),
                ttft_ms=ttft_ms,
                translated_usage=lambda: (
                    getattr(ctx.request.state, "llmgateway_translated_anthropic_stream", False),
                    getattr(ctx.request.state, "llmgateway_translated_openai_usage", None),
                ),
            )
            chat_accounting_handoff.publish_stream_observer(
                builder.observe,
                build_partial=builder.build_partial,
            )
            return response_data
        if not isinstance(response_data, Mapping):
            raise AccountingValidationError
        chat_accounting_handoff.publish(
            build_direct_chat_terminal_observation(
                response_data,
                provider=provider_name,
                model=provider_model,
                cost_rate_registry=cost_rate_registry,
            )
        )
        return response_data

    def _record_rejected_response(self, response: object, error: object, *, stream_fully_read: bool = False) -> None:
        ctx = self._context
        if not isinstance(response, Mapping):
            usage = getattr(error, "upstream_usage", None)
            if usage is None:
                observed_usage = getattr(response, "llmgateway_upstream_usage", None)
                # Usage of a stream that reached [DONE] is final even without
                # a cost: the cost is then computed locally from token counts.
                if isinstance(observed_usage, Mapping) and (
                    observed_usage.get("cost") is not None or (stream_fully_read and observed_usage)
                ):
                    usage = observed_usage
            if isinstance(usage, Mapping) and usage:
                response = {"usage": usage}
        if not isinstance(response, Mapping):
            return
        if not isinstance(ctx.cost_rate_registry, Mapping):
            if ctx.chat_accounting_handoff is not None:
                raise AccountingValidationError
            return
        component = rejected_token_component(
            response,
            provider=ctx.provider_name,
            model=ctx.provider_model,
            cost_rate_registry=ctx.cost_rate_registry,
        )
        if component is not None:
            self._state.rejected_cost = None if component.usage.cost_unavailable else component.usage.cost
            if ctx.chat_accounting_handoff is not None:
                ctx.chat_accounting_handoff.record_rejected_component(component)

    async def _apply_selected_key(self, selected: SelectedUpstreamKey) -> None:
        """Re-resolve auth for a mid-attempt upstream key switch.

        Updates ``provider_api_key`` / ``upstream_key_fingerprint`` /
        ``auth_material`` in the state so subsequent attempt bookkeeping
        (tracking, cooldown, accounting) sees the new key, then merges the
        refreshed auth headers into the already-built ``headers`` dict. The
        auth-header *name* (``Authorization`` / ``x-api-key``) does not
        depend on the key value, so overwriting via ``update`` is safe.
        """
        ctx = self._context
        state = self._state
        state.provider_api_key = selected.api_key
        state.upstream_key_fingerprint = selected.fingerprint
        state.auth_material = await self._hooks.resolve_provider_auth_material(
            ctx.request,
            provider_name=ctx.provider_name or "unknown",
            provider_config=self.target.provider_config,
            api_key=state.provider_api_key,
        )
        if state.auth_material.upstream_key_fingerprint:
            state.upstream_key_fingerprint = state.auth_material.upstream_key_fingerprint
        state.headers.update(state.auth_material.headers)

    async def _acquire_upstream_slot(self) -> UpstreamConcurrencyLease | None:
        """Occupy a slot, retrying key selection if a concurrent request won it."""
        ctx = self._context
        target = self.target
        max_concurrency = target.key_limits.max_concurrency if target.key_limits is not None else None
        for _ in target.key_candidates:
            lease = ctx.upstream_routing_state.acquire_concurrency(
                ctx.provider_name or "unknown",
                self._state.upstream_key_fingerprint,
                max_concurrency=max_concurrency,
            )
            if lease is not None:
                return lease
            selected = self._select_upstream_key()
            if not selected.available:
                return None
            await self._apply_selected_key(selected)
        return None

    @staticmethod
    async def _attach_stream_slot(
        response_data: object, lease: UpstreamConcurrencyLease
    ) -> object:
        if not isinstance(response_data, StreamingResponse):
            lease.release()
            return response_data

        async def _release() -> None:
            lease.release()

        return attach_streaming_response_close_callback(response_data, _release)

    async def _close_stream_after_postprocess_failure(self, response_data: object) -> None:
        if isinstance(response_data, StreamingResponse):
            try:
                await response_data.aclose()
            except Exception as cleanup_exc:
                self._hooks.logging.warning(
                    "Stream cleanup suppressed for primary postprocess failure type=%s",
                    safe_exception_type_name(cleanup_exc),
                )

    def _budget_exhausted(self) -> bool:
        total_attempts_budget = self._context.total_attempts_budget
        return total_attempts_budget is not None and self._state.attempt_number > total_attempts_budget

    def _track_attempt_start(self) -> dict[str, Any] | str:
        ctx = self._context
        target = self.target
        upstream_key_fingerprint = self._state.upstream_key_fingerprint
        # Checked before record_attempt_start: a skipped attempt is not a
        # request and must not land in the rpm/rpd windows.
        breaker = target.circuit_breaker
        if breaker is not None:
            admission = ctx.upstream_routing_state.circuit_admit(ctx.provider_name or "unknown", breaker)
            if not admission.allowed:
                self._append_attempt_entry(upstream_key_fingerprint, error_class="circuit_open")
                return admission.reason or "provider circuit breaker is open"
            self._state.circuit_probe = admission.probe
        blocked = ctx.upstream_routing_state.record_attempt_start(
            ctx.provider_name or "unknown",
            ctx.provider_model or "unknown",
            upstream_key_fingerprint,
            limits=target.model_limits,
            key_limits=target.key_limits,
        )
        if blocked:
            # Nothing is sent, so the half-open probe slot is not used up.
            self._release_circuit_probe()
            return blocked
        ctx.request.state.llmgateway_upstream_key_fingerprint = upstream_key_fingerprint
        return self._append_attempt_entry(upstream_key_fingerprint)

    def _append_attempt_entry(
        self, upstream_key_fingerprint: Any, *, error_class: str | None = None
    ) -> dict[str, Any]:
        ctx = self._context
        attempts = getattr(ctx.request.state, "llmgateway_fallback_attempts", None)
        if not isinstance(attempts, list):
            attempts = []
            ctx.request.state.llmgateway_fallback_attempts = attempts
        attempt_entry: dict[str, Any] = {
            "provider": ctx.provider_name,
            "model": ctx.provider_model,
            "upstream_key_fingerprint": upstream_key_fingerprint,
            "error_class": error_class,
            "http_status": None,
        }
        attempts.append(attempt_entry)
        return attempt_entry

    def _release_circuit_probe(self) -> None:
        state = self._state
        if state.circuit_probe:
            state.circuit_probe = False
            self._context.upstream_routing_state.circuit_release_probe(self._context.provider_name or "unknown")

    def _track_attempt_result(
        self, attempt_entry: dict[str, Any], success: bool, error_detail_val: object | None
    ) -> bool:
        """Record the attempt outcome; return whether it is a rate-limit/quota
        block on this upstream key that should trigger an immediate key
        switch (``False`` on success).
        """
        ctx = self._context
        breaker = self.target.circuit_breaker
        if breaker is not None:
            ctx.upstream_routing_state.circuit_record(
                ctx.provider_name or "unknown",
                breaker,
                failed=(not success) and is_circuit_breaker_failure(error_detail_val),
                probe=self._state.circuit_probe,
                success=success,
                error_detail=error_detail_val,
            )
            self._state.circuit_probe = False
        self._record_reliability_outcome(success, error_detail_val)
        if success:
            ctx.upstream_routing_state.record_success(
                ctx.provider_name or "unknown",
                ctx.provider_model or "unknown",
                self._state.upstream_key_fingerprint,
            )
            return False
        temporary = _is_temporary_model_failure(error_detail_val)
        rate_limited = ctx.upstream_routing_state.record_failure(
            ctx.provider_name or "unknown",
            ctx.provider_model or "unknown",
            self._state.upstream_key_fingerprint,
            error_detail_val,
            temporary=temporary,
            apply_penalty=bool(ctx.model_fallback_rule.get("dynamic_penalty_enabled")),
            retry_after=_extract_retry_after(error_detail_val),
            retry_after_floor_seconds=_extract_retry_after_for_cooldown(error_detail_val),
        )
        attempt_entry["error_class"] = self._hooks.classify_error(error_detail_val) or "unknown"
        attempt_entry["http_status"] = getattr(error_detail_val, "status_code", None)
        return rate_limited

    def _record_rate_limit_observations(
        self, target_url_value: str, response_headers: dict[str, str]
    ) -> None:
        if not response_headers:
            return
        ctx = self._context
        for observation in parse_ratelimit_headers(
            target_url_value,
            response_headers,
            now_monotonic=time.monotonic(),
            now_wall=time.time(),
        ):
            ctx.upstream_routing_state.record_observed_limit(
                ctx.provider_name or "unknown",
                ctx.provider_model or "unknown",
                self._state.upstream_key_fingerprint,
                axis=observation.axis,
                limit=observation.limit,
                remaining=observation.remaining,
                reset_at_monotonic=observation.reset_at_monotonic,
                source="header",
            )

    def _maybe_downgrade_forced_tool_choice(self, error_detail_val: object) -> bool:
        """Learn a forced-``tool_choice`` rejection; report whether to retry.

        The downgrade weakens the caller's request, so it is driven purely by
        the upstream's own verdict: it happens only after that upstream
        rejected the forced form, and what was learned is remembered per
        (provider, model) so later requests skip the doomed attempt entirely.
        """
        ctx = self._context
        state = self._state
        if state.tool_choice_downgrade_used or self.target.is_anthropic_provider:
            return False
        if not is_forced_tool_choice_unsupported_error(error_detail_val):
            return False
        if not downgrade_forced_tool_choice(state.provider_payload_template):
            return False
        state.tool_choice_downgrade_used = True
        ctx.upstream_routing_state.record_forced_tool_choice_unsupported(
            ctx.provider_name or "unknown", ctx.provider_model or "unknown"
        )
        self._hooks.logging.warning(
            "Model '%s' in provider '%s' rejected a forced tool_choice; retrying it as "
            "'auto' without consuming a retry, and remembering the rejection for "
            "subsequent requests.",
            ctx.provider_model,
            ctx.provider_name,
        )
        return True

    @staticmethod
    def _thinking_budget_conflicts(payload: dict[str, Any], cap: int) -> int | None:
        """Return ``thinking.budget_tokens`` when it would not fit under ``cap``.

        Anthropic requires budget_tokens < max_tokens. The gateway does not
        rewrite the client's thinking budget, so a limit lowered to a cap at or
        below it would only trade one 400 for another.
        """
        thinking = payload.get("thinking")
        budget = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
        if isinstance(budget, int) and not isinstance(budget, bool) and cap <= budget:
            return budget
        return None

    def _maybe_clamp_completion_limit(self, error_detail_val: object) -> bool:
        """Learn an output-token ceiling from a rejected limit; report whether to retry.

        Only lowers limits the request already carries, and remembers the
        ceiling per (provider, model) so later requests are sent lowered.
        """
        ctx = self._context
        state = self._state
        if state.output_cap_retry_used:
            return False
        cap = parse_completion_token_cap_from_error(error_detail_val)
        if cap is None:
            return False
        provider = ctx.provider_name or "unknown"
        model = ctx.provider_model or "unknown"
        payload = state.provider_payload_template
        budget = self._thinking_budget_conflicts(payload, cap)
        if budget is not None:
            ctx.upstream_routing_state.record_output_token_cap(provider, model, cap)
            self._hooks.logging.warning(
                "Model '%s' in provider '%s' reports an output ceiling of %s, but thinking.budget_tokens "
                "is %s; not lowering the limit (it would be rejected again).",
                model,
                provider,
                cap,
                budget,
            )
            return False
        reduced = clamp_completion_limit(payload, cap)
        if not reduced:
            self._hooks.logging.warning(
                "Model '%s' in provider '%s' reports an output ceiling of %s but the request limit(s) "
                "are already <= %s; not retrying.",
                model,
                provider,
                cap,
                cap,
            )
            return False
        state.output_cap_retry_used = True
        effective = ctx.upstream_routing_state.record_output_token_cap(provider, model, cap)
        self._hooks.logging.warning(
            "Model '%s' in provider '%s' rejected the output-token limit (%s); learned ceiling is %s. "
            "Retrying once with the limit lowered to %s without consuming a retry, and remembering "
            "the ceiling for subsequent requests.",
            model,
            provider,
            ", ".join(reduced),
            effective,
            cap,
        )
        return True

    async def _execute_single_attempt(
        self,
        attempt_payload: dict,
        *,
        sub_provider: str | None = None,
    ) -> tuple[AttemptAction, object]:
        try:
            sent = await self._send(attempt_payload)
            if not isinstance(sent, _SendResult):
                return sent
            response_data, error_detail = await self._postprocess(sent, sub_provider)
            if response_data and error_detail is None:
                return "success", await self._complete_success(
                    response_data, sent.attempt_entry, sent.duration_ms, sub_provider
                )
            return await self._handle_failure(
                error_detail, attempt_payload, sent.attempt_entry, sent.duration_ms, sub_provider
            )
        finally:
            # No verdict recorded (cancelled, raised): free the probe slot so
            # the half-open breaker cannot stay blocked.
            self._release_circuit_probe()

    async def _send(self, attempt_payload: dict) -> _SendResult | tuple[AttemptAction, object]:
        """Occupy a slot, start tracking and make the upstream call."""
        ctx = self._context
        target = self.target
        state = self._state
        await _resize_reservation_for_attempt(
            ctx.request,
            payload=attempt_payload,
            request_body_json=ctx.request_body_json,
            provider=ctx.provider_name,
            model=ctx.provider_model,
            cost_rate_registry=ctx.cost_rate_registry,
        )
        concurrency_lease = await self._acquire_upstream_slot()
        if concurrency_lease is None:
            return (
                "return_error",
                f"No upstream key is currently available for provider '{ctx.provider_name}' "
                f"and model '{ctx.provider_model}': shared key max concurrency reached.",
            )

        try:
            update_active_request(
                ctx.request,
                gateway_model=ctx.requested_model,
                operation=getattr(ctx.request.state, "llmgateway_operation", "chat"),
                provider=ctx.provider_name,
                model=ctx.provider_model,
                upstream_key_fingerprint=state.upstream_key_fingerprint,
            )
        except BaseException:
            concurrency_lease.release()
            raise
        attempt_entry = self._track_attempt_start()
        if isinstance(attempt_entry, str):
            concurrency_lease.release()
            self._record_event(
                False,
                attempt_entry,
                0,
                upstream_key_fingerprint=state.upstream_key_fingerprint,
                # A breaker skip must not eat the chain's max_total_attempts.
                advance=not is_circuit_open_reason(attempt_entry),
            )
            if is_circuit_open_reason(attempt_entry) and state.upstream_failure_seen:
                # The breaker opened on this rule's own failures: report the real
                # upstream error; the skip stays in the event log and attempts[].
                return "return_error", state.last_error_detail
            return "return_error", attempt_entry
        t0 = time.monotonic()
        response_headers: dict[str, str] = {}
        upstream_streaming = ctx.is_streaming or target.upstream_stream_only
        try:
            response_data, error_detail = await self._hooks.make_llm_request(
                ctx.http_client,
                target.target_url,
                state.headers,
                attempt_payload,
                upstream_streaming,
                response_headers_sink=response_headers,
                **target.stream_request_kwargs,
            )
            if (
                not ctx.is_streaming
                and target.upstream_stream_only
                and isinstance(response_data, StreamingResponse)
                and error_detail is None
            ):
                response_data = await collect_responses_stream_to_chat(
                    response_data,
                    max_event_bytes=ctx.stream_event_max_bytes or STREAM_EVENT_MAX_BYTES,
                )
                if response_data.get("error"):
                    error_detail = str(response_data["error"])
                    response_data = None
        except BaseException:
            concurrency_lease.release()
            raise
        upstream_response = response_data if error_detail is None else None
        if ctx.is_streaming and response_data is not None and error_detail is None:
            response_data = await self._attach_stream_slot(response_data, concurrency_lease)
        elif not ctx.is_streaming or response_data is None or error_detail is not None:
            concurrency_lease.release()
        duration_ms = int((time.monotonic() - t0) * 1000)
        self._record_rate_limit_observations(target.target_url, response_headers)
        return _SendResult(response_data, error_detail, upstream_response, attempt_entry, duration_ms)

    async def _postprocess(self, sent: _SendResult, sub_provider: str | None) -> tuple[object, object]:
        """Convert the upstream reply and run the model-behavior detectors.

        Returns ``(response, error)``; exactly one of them is meaningful.
        """
        ctx = self._context
        target = self.target
        response_data = sent.response
        error_detail = sent.error
        upstream_response = sent.upstream_response
        stream_fully_read = False

        if response_data is not None and error_detail is None and target.is_responses_provider:
            if ctx.is_streaming:
                try:
                    response_data = responses_stream_to_chat(
                        response_data, ctx.provider_model, max_event_bytes=ctx.stream_event_max_bytes or STREAM_EVENT_MAX_BYTES
                    )
                except BaseException:
                    await self._close_stream_after_postprocess_failure(response_data)
                    raise
            elif not target.upstream_stream_only:
                response_data = responses_response_to_chat(response_data)
                if response_data.get("error"):
                    error_detail = str(response_data["error"])
                    response_data = None

        if (
            response_data
            and error_detail is None
            and ctx.is_streaming
            and isinstance(response_data, StreamingResponse)
        ):
            stream_response = response_data
            try:
                response_data, error_detail = await detect_upstream_provider_error_stream(
                    stream_response,
                    ctx.provider_model,
                    is_anthropic_provider=target.is_anthropic_provider,
                    max_buffered_bytes=ctx.stream_event_max_bytes,
                )
            except BaseException:
                await self._close_stream_after_postprocess_failure(stream_response)
                raise
            if error_detail is not None:
                await self._close_stream_after_postprocess_failure(stream_response)
                if getattr(error_detail, "behavior_class", None) == "stream_probe_overflow":
                    # Not an upstream-provider error; the probe already logged the overflow.
                    pass
                elif sub_provider is not None:
                    self._hooks.logging.warning(
                        "Detected upstream-provider error response from model '%s' via provider '%s' sub-provider '%s'.",
                        ctx.provider_model,
                        ctx.provider_name,
                        sub_provider,
                    )
                else:
                    self._hooks.logging.warning(
                        "Detected upstream-provider error response from model '%s' via provider '%s'.",
                        ctx.provider_model,
                        ctx.provider_name,
                    )
                response_data = None

        response_data, error_detail = await _apply_leading_ideograph_check(
            response_data,
            error_detail,
            providers_config=ctx.providers_config,
            provider_name=ctx.provider_name,
            provider_model=ctx.provider_model,
            is_streaming=ctx.is_streaming,
            is_anthropic_provider=target.is_anthropic_provider,
            close_stream=self._close_stream_after_postprocess_failure,
            max_event_bytes=ctx.stream_event_max_bytes or STREAM_EVENT_MAX_BYTES,
        )

        if (
            response_data
            and error_detail is None
            and ctx.is_streaming
            and target.response_validator is not None
            and isinstance(response_data, StreamingResponse)
        ):
            # Before _observe_success(): a rejected stream must not burn the
            # one-shot accounting handoff.
            response_data, error_detail, stream_fully_read = await self._validate_stream_schema(
                response_data, upstream_response
            )
            if error_detail is not None:
                self._log_schema_failure(error_detail, sub_provider)

        if response_data and error_detail is None and not ctx.is_streaming:
            # Detection must run before _observe_success(): the accounting
            # handoff is one-shot, and publishing on a degenerate attempt
            # would burn it before the eventual successful attempt.
            behavior_detail = detect_upstream_provider_error_non_stream(
                response_data,
                ctx.provider_model,
                is_anthropic_provider=target.is_anthropic_provider,
            ) or detect_degenerate_non_stream_response(
                response_data,
                ctx.request_body_json,
                is_anthropic_provider=target.is_anthropic_provider,
            )
            if behavior_detail is not None:
                degenerate_summary = describe_degenerate_response(
                    response_data,
                    is_anthropic_provider=target.is_anthropic_provider,
                    include_full_text=settings.log_fallback_full_messages,
                )
                if sub_provider is not None:
                    self._hooks.logging.warning(
                        "Detected degenerate response (%s) from model '%s' via provider '%s' sub-provider '%s'. %s",
                        behavior_detail.behavior_class,
                        ctx.provider_model,
                        ctx.provider_name,
                        sub_provider,
                        degenerate_summary,
                    )
                else:
                    self._hooks.logging.warning(
                        "Detected degenerate response (%s) from model '%s' via provider '%s'. %s",
                        behavior_detail.behavior_class,
                        ctx.provider_model,
                        ctx.provider_name,
                        degenerate_summary,
                    )
                error_detail = behavior_detail
                response_data = None
            else:
                rescue_failure = self._apply_non_stream_tool_call_rescue(response_data)
                if rescue_failure is not None:
                    if sub_provider is not None:
                        self._hooks.logging.warning(
                            "Tool-call rescue failed (%s) for model '%s' via provider '%s' sub-provider '%s'.",
                            rescue_failure.behavior_class,
                            ctx.provider_model,
                            ctx.provider_name,
                            sub_provider,
                        )
                    else:
                        self._hooks.logging.warning(
                            "Tool-call rescue failed (%s) for model '%s' via provider '%s'.",
                            rescue_failure.behavior_class,
                            ctx.provider_model,
                            ctx.provider_name,
                        )
                    error_detail = rescue_failure
                    response_data = None
                elif target.response_validator is not None:
                    schema_failure = await self._validate_schema_text(
                        extract_non_stream_response_text(
                            response_data,
                            is_anthropic_provider=target.is_anthropic_provider,
                        ),
                        upstream_response=upstream_response,
                    )
                    if schema_failure is not None:
                        self._log_schema_failure(schema_failure, sub_provider)
                        error_detail = schema_failure
                        response_data = None

        if error_detail is not None:
            self._record_rejected_response(upstream_response, error_detail, stream_fully_read=stream_fully_read)
        return response_data, error_detail

    async def _complete_success(
        self,
        response_data: object,
        attempt_entry: dict[str, Any],
        duration_ms: int,
        sub_provider: str | None,
    ) -> object:
        """Publish accounting, translate the dialect and record the success."""
        ctx = self._context
        target = self.target
        state = self._state
        try:
            response_data = self._observe_success(response_data)
        except BaseException:
            if ctx.is_streaming:
                await self._close_stream_after_postprocess_failure(response_data)
            raise
        # Before the dialect translation: it drops the TTFT attribute.
        self._record_latency_sample(response_data, duration_ms)
        if target.is_anthropic_provider:
            if target.client_expects_anthropic:
                # Native end-to-end Anthropic: skip the lossy OpenAI
                # round-trip. ``anthropic_messages`` reads this flag
                # and forwards the payload/stream as-is.
                ctx.request.state.llmgateway_response_is_anthropic_raw = True
            elif ctx.is_streaming:
                try:
                    response_data = _anthropic_stream_to_openai(
                        ctx.request,
                        response_data,
                        ctx.requested_model,
                        tool_name_reverse_map=state.anthropic_tool_name_reverse_map,
                    )
                except BaseException:
                    await self._close_stream_after_postprocess_failure(response_data)
                    raise
            else:
                response_data = _anthropic_response_to_openai(
                    response_data,
                    ctx.requested_model,
                    tool_name_reverse_map=state.anthropic_tool_name_reverse_map,
                )
        ctx.request.state.llmgateway_provider = ctx.provider_name
        ctx.request.state.llmgateway_provider_model = ctx.provider_model
        ctx.request.state.llmgateway_response_is_anthropic_provider = target.is_anthropic_provider
        ctx.request.state.llmgateway_upstream_key_fingerprint = state.upstream_key_fingerprint
        self._track_attempt_result(attempt_entry, True, None)
        self._record_event(True, None, duration_ms, upstream_key_fingerprint=state.upstream_key_fingerprint)
        if sub_provider is not None:
            self._hooks.logging.info(
                "Connection success with model '%s' in provider '%s' via '%s'. %s response...",
                ctx.provider_model,
                ctx.provider_name,
                sub_provider,
                "Starting streaming" if ctx.is_streaming else "Received",
            )
        else:
            self._hooks.logging.info(
                "Connection success to model '%s' in provider '%s'. %s response...",
                ctx.provider_model,
                ctx.provider_name,
                "Starting streaming" if ctx.is_streaming else "Waiting",
            )
        return response_data

    def _record_reliability_outcome(self, success: bool, error_detail_val: object | None) -> None:
        """Feed the attempt outcome to the success rate used by ``strategy=p2c``."""
        ctx = self._context
        stats = ctx.latency_stats
        if stats is None or not isinstance(ctx.provider_name, str) or not isinstance(ctx.provider_model, str):
            return
        if success or _counts_against_reliability(error_detail_val):
            stats.record_outcome(ctx.provider_name, ctx.provider_model, success)

    def _record_latency_sample(self, response_data: object, duration_ms: int) -> None:
        """Feed the successful attempt's speed to ``strategy=fastest``."""
        ctx = self._context
        stats = ctx.latency_stats
        if stats is None or not isinstance(ctx.provider_name, str) or not isinstance(ctx.provider_model, str):
            return
        if ctx.is_streaming:
            ttft_ms = getattr(response_data, "llmgateway_ttft_ms", None)
            if isinstance(ttft_ms, int) and not isinstance(ttft_ms, bool):
                stats.record_ttft(ctx.provider_name, ctx.provider_model, ttft_ms)
            return
        usage = response_data.get("usage") if isinstance(response_data, Mapping) else None
        if not isinstance(usage, Mapping):
            return
        completion_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
        if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) and completion_tokens > 0:
            stats.record_ms_per_token(ctx.provider_name, ctx.provider_model, duration_ms, completion_tokens)

    async def _handle_failure(
        self,
        error_detail: object,
        attempt_payload: dict,
        attempt_entry: dict[str, Any],
        duration_ms: int,
        sub_provider: str | None,
    ) -> tuple[AttemptAction, object]:
        """Record the failure and decide how the retry loop continues."""
        ctx = self._context
        target = self.target
        state = self._state
        self._record_event(False, error_detail, duration_ms, attempt_payload, state.upstream_key_fingerprint)
        key_blocking_failure = self._track_attempt_result(attempt_entry, False, error_detail)
        key_blocking_failure = key_blocking_failure or ctx.upstream_routing_state.has_zero_remaining_quota_block(
            ctx.provider_name or "unknown", ctx.provider_model or "unknown", state.upstream_key_fingerprint
        )
        if sub_provider is not None:
            _log_failed_attempt_warning(
                ctx.provider_model,
                ctx.provider_name,
                error_detail,
                target.target_url,
                attempt_payload,
                sub_provider=sub_provider,
            )
            state.last_error_detail = (
                f"Model '{ctx.provider_model}' failed from provider '{ctx.provider_name}' "
                f"and sub-provider {sub_provider} : {error_detail}"
            )
        else:
            _log_failed_attempt_warning(
                ctx.provider_model,
                ctx.provider_name,
                error_detail,
                target.target_url,
                attempt_payload,
            )
            state.last_error_detail = f"Model {ctx.provider_model} failed with provider '{ctx.provider_name}': {error_detail}"
        state.upstream_failure_seen = True

        is_behavior_class_failure = bool(getattr(error_detail, "behavior_class", None))
        is_stop_worthy_context_overflow = (
            ctx.stop_after_context_overflow and _is_context_overflow_error(error_detail)
        )
        # Checked before the key switch: a rejected tool_choice is a
        # property of the request, so another key would be refused too.
        if self._maybe_downgrade_forced_tool_choice(error_detail):
            return "retry_immediately", error_detail
        # Same reasoning: a rejected output limit belongs to the request, not
        # to the key; another key would be refused too.
        if self._maybe_clamp_completion_limit(error_detail):
            return "retry_immediately", error_detail
        if (
            key_blocking_failure
            and not is_behavior_class_failure
            and not is_stop_worthy_context_overflow
            and state.key_switches_used < target.key_switch_budget
            and not self._budget_exhausted()
        ):
            next_selected = self._select_upstream_key()
            if next_selected.available and next_selected.fingerprint != state.upstream_key_fingerprint:
                state.key_switches_used += 1
                await self._apply_selected_key(next_selected)
                if sub_provider is not None:
                    self._hooks.logging.info(
                        "Switching upstream key for model '%s' on sub-provider '%s' in "
                        "provider '%s' after a rate-limit/quota block (switch %s/%s); "
                        "retrying the same sub-provider without consuming a retry.",
                        ctx.provider_model,
                        sub_provider,
                        ctx.provider_name,
                        state.key_switches_used,
                        target.key_switch_budget,
                    )
                else:
                    self._hooks.logging.info(
                        "Switching upstream key for model '%s' in provider '%s' after a "
                        "rate-limit/quota block (switch %s/%s); retrying the same rule "
                        "without consuming a retry.",
                        ctx.provider_model,
                        ctx.provider_name,
                        state.key_switches_used,
                        target.key_switch_budget,
                    )
                return "retry_immediately", error_detail
        if is_behavior_class_failure:
            behavior_class = getattr(error_detail, "behavior_class", None)
            if behavior_class in _PROVIDER_TEXT_SKIP_BEHAVIORS:
                _remember_ideograph_provider_skip(ctx.request, ctx.provider_name)
            if sub_provider is not None:
                self._hooks.logging.warning(
                    "Model behavior failure (%s) detected on model '%s' sub-provider '%s'; skipping local retry.",
                    error_detail.behavior_class,
                    ctx.provider_model,
                    sub_provider,
                )
            else:
                self._hooks.logging.warning(
                    "Model behavior failure (%s) detected on model '%s'; skipping local retry.",
                    error_detail.behavior_class,
                    ctx.provider_model,
                )
            return "return_error", state.last_error_detail
        if is_stop_worthy_context_overflow:
            if sub_provider is not None:
                self._hooks.logging.warning(
                    "Context overflow detected on model '%s' sub-provider '%s' before retry; returning to dispatcher.",
                    ctx.provider_model,
                    sub_provider,
                )
            else:
                self._hooks.logging.warning(
                    "Context overflow detected on model '%s' before retry; returning to dispatcher.",
                    ctx.provider_model,
                )
            return "return_error", state.last_error_detail
        status_code = getattr(error_detail, "status_code", None)
        if status_code in NON_RETRYABLE_STATUS_CODES:
            self._hooks.logging.warning(
                "Model '%s' in provider '%s'%s returned non-retryable HTTP %s; skipping local retry.",
                ctx.provider_model,
                ctx.provider_name,
                f" sub-provider '{sub_provider}'" if sub_provider is not None else "",
                status_code,
            )
            return "no_retry", state.last_error_detail
        if sub_provider is None:
            self._hooks.logging.debug(
                "Continuing after failed attempt for model '%s' in provider '%s'.",
                ctx.provider_model,
                ctx.provider_name,
            )
        return "failed", error_detail

    def _prompt_cache_dialect(self) -> str | None:
        """Return the marker dialect when this target has prompt_cache=auto."""
        ctx = self._context
        dialect = prompt_cache_dialect(self.target.provider_config, ctx.provider_model)
        if dialect is None or resolve_prompt_cache_mode(self.target.provider_config, ctx.provider_model) != "auto":
            return None
        return dialect

    def _client_marked_messages(self) -> list | None:
        """Marked OpenAI messages of an Anthropic client, if they match this request body."""
        stored = getattr(self._context.request.state, "llmgateway_cache_marked_messages", None)
        if not isinstance(stored, tuple) or len(stored) != 2:
            return None
        base_messages, marked_messages = stored
        # Fusion and Router build their own bodies; the marked copy belongs to the
        # original one only.
        if self._context.request_body_json.get("messages") is not base_messages:
            return None
        return marked_messages

    async def _apply_prompt_cache(self, payload: dict, dialect: str) -> dict:
        """Add automatic cache_control markers for a prompt_cache=auto target; never mutates ``payload``."""
        ctx = self._context
        original_anthropic_payload = getattr(ctx.request.state, "llmgateway_original_anthropic_payload", None)
        if (
            has_client_cache_markers(payload)
            or has_client_cache_markers(ctx.request_body_json)
            or (isinstance(original_anthropic_payload, dict) and has_client_cache_markers(original_anthropic_payload))
        ):
            self._hooks.logging.debug("Client cache_control present, auto prompt cache markers skipped.")
            return payload
        prompt_tokens = await _cached_prompt_token_estimate(ctx.request, ctx.request_body_json, ctx.provider_model)
        if prompt_tokens < PROMPT_CACHE_MIN_PROMPT_TOKENS:
            return payload
        payload, added = apply_prompt_cache_markers(payload, dialect, prompt_tokens=prompt_tokens)
        if added:
            self._hooks.logging.info(
                "Added %s automatic prompt cache markers for model '%s' in provider '%s'.",
                added,
                ctx.provider_model,
                ctx.provider_name,
            )
        return payload

    async def _prepare(self) -> AttemptResult | None:
        """Resolve the target, key, headers and payload template.

        Returns the attempt result for an early exit, ``None`` to proceed.
        """
        ctx = self._context
        state = self._state
        provider_name = ctx.provider_name
        provider_model = ctx.provider_model
        request = ctx.request
        model_fallback_rule = ctx.model_fallback_rule

        provider_config = ctx.providers_config.get(provider_name)
        if provider_config is None:
            self._hooks.logging.error(
                "Provider '%s' referenced by model '%s' is missing from providers configuration.",
                provider_name,
                ctx.requested_model,
            )
            self._record_event(False, "Configured provider is unavailable for the requested model.", 0)
            return None, "Configured provider is unavailable for the requested model.", state.attempt_number

        provider_base_url = provider_config.baseUrl
        upstream_key_pool_name = model_fallback_rule.get("upstream_key_pool")
        try:
            key_candidates, key_pool_config, key_pool_name = _upstream_key_candidates_for_provider(
                provider_name,
                provider_config,
                upstream_key_pool_name,
            )
        except ValueError as exc:
            error_detail = f"Invalid upstream key routing configuration for provider '{provider_name}': {exc}"
            self._hooks.logging.error(error_detail)
            self._record_event(False, error_detail, 0)
            return None, error_detail, state.attempt_number

        affinity_enabled = _provider_key_routing_affinity_enabled(provider_config, key_pool_config)
        affinity_header = _provider_key_routing_affinity_header(provider_config, key_pool_config)
        shared_limits = getattr(provider_config, "upstream_limits", None)
        is_anthropic_provider = getattr(provider_config, "type", "openai") == "anthropic"
        models_metadata = getattr(provider_config, "models", None)
        model_metadata = models_metadata.get(provider_model, {}) if isinstance(models_metadata, Mapping) else {}
        is_responses_provider = isinstance(model_metadata, Mapping) and model_metadata.get("api_type") == "responses"
        upstream_stream_only = (
            is_responses_provider
            and isinstance(model_metadata, Mapping)
            and model_metadata.get("stream_only") is True
        )
        if is_anthropic_provider:
            target_url = f"{provider_base_url.rstrip('/')}/v1/messages"
        else:
            target_path = "responses" if is_responses_provider else "chat/completions"
            target_url = f"{provider_base_url.rstrip('/')}/{target_path}"
        self._target = target = AttemptTarget(
            provider_config=provider_config,
            key_candidates=key_candidates,
            key_pool_name=key_pool_name,
            strategy=_provider_key_routing_strategy(provider_config, key_pool_config),
            session_id=request.headers.get(affinity_header) if affinity_enabled else None,
            affinity_scope=_affinity_scope_for_request(request) if affinity_enabled else None,
            affinity_ttl_seconds=_provider_key_routing_affinity_ttl(provider_config, key_pool_config),
            model_limits=upstream_limits_for_model(provider_config, provider_model or ""),
            key_limits=UpstreamQuotaLimits.from_mapping(
                shared_limits.model_dump() if shared_limits is not None else None
            ),
            circuit_breaker=(
                None
                if model_fallback_rule.get("bypass_circuit_breaker")
                else CircuitBreakerSettings.from_config(getattr(provider_config, "circuit_breaker", None))
            ),
            is_anthropic_provider=is_anthropic_provider,
            is_responses_provider=is_responses_provider,
            upstream_stream_only=upstream_stream_only,
            client_expects_anthropic=isinstance(
                getattr(request.state, "llmgateway_original_anthropic_payload", None),
                dict,
            ),
            client_expects_responses=isinstance(
                getattr(request.state, "llmgateway_original_responses_payload", None),
                dict,
            ),
            tool_call_rescue_enabled=bool(model_fallback_rule.get("tool_call_rescue")) and not is_anthropic_provider,
            request_has_tools_for_rescue=_request_has_tools(ctx.request_body_json),
            response_validator=(
                await response_validator_for_request_async(ctx.request_body_json)
                if model_fallback_rule.get("validate_response_schema")
                else None
            ),
            target_url=target_url,
            stream_request_kwargs=(
                {
                    "stream_observation_capacity": ctx.stream_observation_capacity,
                    "stream_event_max_bytes": ctx.stream_event_max_bytes,
                    "stream_request_id": ctx.request_id,
                }
                if ctx.is_streaming or upstream_stream_only
                else {}
            ),
            key_switch_budget=len(key_candidates),
        )

        selected_key = self._select_upstream_key()
        if not selected_key.available:
            error_detail = (
                f"No upstream key is currently available for provider '{provider_name}' "
                f"and model '{provider_model}': {selected_key.blocked_reason}."
            )
            self._hooks.logging.warning(error_detail)
            if selected_key.blocked_reason and all(
                reason.endswith("shared key max concurrency reached")
                for reason in selected_key.blocked_reason.split("; ")
            ):
                return None, error_detail, state.attempt_number
            self._record_event(False, error_detail, 0, upstream_key_fingerprint=selected_key.fingerprint)
            return None, error_detail, state.attempt_number
        state.provider_api_key = selected_key.api_key
        state.upstream_key_fingerprint = selected_key.fingerprint
        auth_material = await self._hooks.resolve_provider_auth_material(
            request,
            provider_name=provider_name or "unknown",
            provider_config=provider_config,
            api_key=state.provider_api_key,
        )
        state.auth_material = auth_material
        if auth_material.upstream_key_fingerprint:
            state.upstream_key_fingerprint = auth_material.upstream_key_fingerprint

        cache_dialect = self._prompt_cache_dialect()
        if is_anthropic_provider:
            headers = {
                "Content-Type": "application/json",
                "anthropic-version": ANTHROPIC_API_VERSION,
                **auth_material.headers,
            }
            original_anthropic_payload = getattr(
                request.state, "llmgateway_original_anthropic_payload", None
            )
            if isinstance(original_anthropic_payload, dict):
                # Anthropic client → Anthropic provider: preserve every native field
                # (system, cache_control, thinking, ...) that would be lost if we
                # round-tripped through the OpenAI shape.
                provider_payload_template = dict(original_anthropic_payload)
                if "max_tokens" not in provider_payload_template:
                    provider_payload_template["max_tokens"] = ANTHROPIC_DEFAULT_MAX_TOKENS
            else:
                openai_to_anthropic_tool_name_map: dict[str, str] = {}
                # Client cache markers are carried over only for prompt_cache=auto.
                provider_payload_template = _openai_request_to_anthropic_payload(
                    ctx.request_body_json if cache_dialect else remove_cache_markers(ctx.request_body_json),
                    tool_name_map=openai_to_anthropic_tool_name_map,
                )
                state.anthropic_tool_name_reverse_map = {
                    anthropic_name: openai_name
                    for openai_name, anthropic_name in openai_to_anthropic_tool_name_map.items()
                }
            provider_payload_template["model"] = provider_model
            # Anthropic does not accept OpenAI-only flags.
            provider_payload_template.pop("stream_options", None)
            if ctx.is_streaming:
                provider_payload_template["stream"] = True
            else:
                provider_payload_template.pop("stream", None)
        else:
            headers = {
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/LKosoj/LLMApiGateway",
                "X-Title": "LLMGateway",
                **auth_material.headers,
            }
            provider_payload_template = dict(ctx.request_body_json)
            marked_messages = self._client_marked_messages() if cache_dialect else None
            if marked_messages is not None:
                provider_payload_template["messages"] = marked_messages
            provider_payload_template["model"] = provider_model
            if provider_name == "openrouter" and "usage" not in provider_payload_template:
                provider_payload_template["usage"] = {"include": True}

        custom_body_params = model_fallback_rule.get("custom_body_params", {})
        if custom_body_params:
            for key, value in custom_body_params.items():
                provider_payload_template[key] = value

        provider_payload_template = apply_payload_transforms(
            provider_payload_template,
            model_fallback_rule.get("payload_transforms"),
        )

        if ctx.is_streaming and not is_anthropic_provider:
            # Force the upstream to emit a final usage chunk for every
            # OpenAI-compatible streaming call, regardless of what the client
            # requested, so the accounting engine always sees real usage instead
            # of having to release the reservation unbilled. Applied last (after
            # custom_body_params and payload_transforms, both of which can
            # otherwise overwrite the whole "stream_options" key) and merged so
            # any other stream_options entries configured through those
            # mechanisms are preserved.
            stream_options = provider_payload_template.get("stream_options")
            if isinstance(stream_options, dict):
                # custom_body_params are copied in by reference, so this dict can
                # still be the one owned by the loaded rule: mutating it in place
                # would leak the forced flag back into the shared config.
                stream_options = dict(stream_options)
            else:
                stream_options = {}
            stream_options["include_usage"] = True
            provider_payload_template["stream_options"] = stream_options

        custom_headers = model_fallback_rule.get("custom_headers", {})
        if custom_headers:
            for key, value in custom_headers.items():
                # Defense-in-depth: loader already blocks these via FallbackModelRule
                # validation, but a hot-reload or in-memory mutation must never end up
                # overriding Authorization / Cookie / X-Api-Key at the provider call.
                if key.lower() in SECURITY_HEADER_NAMES:
                    self._hooks.logging.warning(
                        "Blocked protected header '%s' from custom_headers for rule '%s' (provider=%s).",
                        key,
                        ctx.requested_model,
                        provider_name,
                    )
                    continue
                headers[key] = value
        state.headers = headers
        state.provider_payload_template = provider_payload_template

        if not is_anthropic_provider:
            _normalize_provider_attempt_payload(provider_payload_template, provider_model=provider_model)
            if has_forced_tool_choice(provider_payload_template) and ctx.upstream_routing_state.forced_tool_choice_unsupported(
                provider_name or "unknown", provider_model or "unknown"
            ):
                downgrade_forced_tool_choice(provider_payload_template)
                self._hooks.logging.info(
                    "Model '%s' in provider '%s' is known to reject a forced tool_choice; "
                    "sending it as 'auto' without spending an attempt on the rejection.",
                    provider_model,
                    provider_name,
                )

        learned_cap = ctx.upstream_routing_state.output_token_cap(
            provider_name or "unknown", provider_model or "unknown"
        )
        if (
            learned_cap is not None
            and self._thinking_budget_conflicts(provider_payload_template, learned_cap) is None
            and clamp_completion_limit(provider_payload_template, learned_cap)
        ):
            self._hooks.logging.info(
                "Model '%s' in provider '%s' is known to cap output at %s tokens; "
                "sending the request limit lowered to it without spending an attempt on the rejection.",
                provider_model,
                provider_name,
                learned_cap,
            )

        if cache_dialect:
            provider_payload_template = await self._apply_prompt_cache(provider_payload_template, cache_dialect)
            state.provider_payload_template = provider_payload_template

        state.last_error_detail = f"Model '{provider_model}' failed without an explicit provider error."

        if target.is_responses_provider:
            try:
                state.provider_payload_template = chat_request_to_responses(provider_payload_template)
            except HTTPException as exc:
                error_detail = RequestErrorDetail(str(exc.detail), status_code=exc.status_code)
                # A protocol mismatch rejects this candidate, without charging an
                # upstream request or penalizing its key for a request never sent.
                attempts = getattr(request.state, "llmgateway_fallback_attempts", None)
                if not isinstance(attempts, list):
                    attempts = []
                    request.state.llmgateway_fallback_attempts = attempts
                attempts.append({
                    "provider": provider_name,
                    "model": provider_model,
                    "upstream_key_fingerprint": state.upstream_key_fingerprint,
                    "error_class": self._hooks.classify_error(error_detail),
                    "http_status": exc.status_code,
                })
                self._record_event(
                    False, error_detail, 0, provider_payload_template, state.upstream_key_fingerprint
                )
                self._hooks.logging.warning(
                    "Responses request conversion failed for model '%s' in provider '%s': %s",
                    provider_model, provider_name, exc.detail,
                )
                return None, error_detail, state.attempt_number
            if target.upstream_stream_only and not ctx.is_streaming:
                state.provider_payload_template["stream"] = True
        return None

    async def run(self) -> AttemptResult:
        ctx = self._context
        self._hooks.logging.info(
            "Attempting %s '%s' for gateway model '%s' via provider '%s' and subproviders ordering: %s",
            ctx.attempt_label,
            ctx.provider_model,
            ctx.requested_model,
            ctx.provider_name,
            ctx.subproviders_ordering,
        )
        early_result = await self._prepare()
        if early_result is not None:
            return early_result
        target = self.target
        state = self._state
        remaining_attempts = ctx.retry_count
        excluded_subproviders: set[str] = set()
        while remaining_attempts >= 0:
            if self._budget_exhausted():
                self._hooks.logging.warning(
                    "Chain-wide attempt budget (%s) exhausted before trying %s for model '%s'.",
                    ctx.total_attempts_budget,
                    ctx.provider_model,
                    ctx.requested_model,
                )
                break

            # Sub-provider ordering is an OpenRouter-style hint that has no meaning
            # for native Anthropic providers; force the plain path for them.
            if (
                not ctx.subproviders_ordering
                or not ctx.model_fallback_rule.get("use_provider_order_as_fallback")
                or target.is_anthropic_provider
            ):
                outcome = await self._run_plain_round()
            else:
                outcome = await self._run_subprovider_sweep(excluded_subproviders)
            if isinstance(outcome, tuple):
                return outcome
            if outcome == "retry_immediately":
                continue
            if outcome == "stop":
                break
            if not await self._wait_before_retry(remaining_attempts):
                break
            remaining_attempts -= 1

        return None, state.last_error_detail, state.attempt_number

    async def _run_plain_round(self) -> AttemptResult | _RoundOutcome:
        """One attempt on the rule's target; ``"wait"`` means a retryable failure."""
        ctx = self._context
        target = self.target
        state = self._state
        if ctx.subproviders_ordering and not target.is_anthropic_provider:
            self._hooks.logging.info(
                "Attempting model '%s' in provider '%s' with provider order hint %s",
                ctx.provider_model,
                ctx.provider_name,
                ctx.subproviders_ordering,
            )
        else:
            self._hooks.logging.info("Attempting model '%s' in provider '%s'", ctx.provider_model, ctx.provider_name)

        attempt_payload = dict(state.provider_payload_template)
        if ctx.subproviders_ordering and not target.is_anthropic_provider:
            attempt_payload["provider"] = {"order": ctx.subproviders_ordering, "allow_fallbacks": False}

        action, result_val = await self._execute_single_attempt(attempt_payload)
        if action == "success":
            return result_val, None, state.attempt_number
        if action in ("return_error", "no_retry"):
            return None, result_val, state.attempt_number
        state.last_attempt_error_detail = result_val
        if action == "retry_immediately":
            return "retry_immediately"
        return "wait"

    async def _run_subprovider_sweep(self, excluded_subproviders: set[str]) -> AttemptResult | _RoundOutcome:
        """Try every sub-provider in order; ``"stop"`` means no local re-sweep."""
        ctx = self._context
        state = self._state
        self._hooks.logging.info(
            "Provider '%s' uses sub-provider ordering. Target model: %s. Order: %s",
            ctx.provider_name,
            ctx.provider_model,
            ctx.subproviders_ordering,
        )

        sweep_has_retryable_failure = False
        retry_after_hint = None
        for sub_provider in ctx.subproviders_ordering:
            if sub_provider in excluded_subproviders:
                continue
            if self._budget_exhausted():
                self._hooks.logging.warning(
                    "Chain-wide attempt budget (%s) exhausted before sub-provider '%s' for model '%s'.",
                    ctx.total_attempts_budget,
                    sub_provider,
                    ctx.requested_model,
                )
                break

            while True:
                if self._budget_exhausted():
                    self._hooks.logging.warning(
                        "Chain-wide attempt budget (%s) exhausted before sub-provider '%s' for model '%s'.",
                        ctx.total_attempts_budget,
                        sub_provider,
                        ctx.requested_model,
                    )
                    break
                self._hooks.logging.info(
                    "Attempting model '%s' on sub-provider '%s' in provider '%s'",
                    ctx.provider_model,
                    sub_provider,
                    ctx.provider_name,
                )
                attempt_payload = dict(state.provider_payload_template)
                attempt_payload["provider"] = {"order": [sub_provider], "allow_fallbacks": False}
                action, result_val = await self._execute_single_attempt(
                    attempt_payload,
                    sub_provider=sub_provider,
                )
                if action == "success":
                    return result_val, None, state.attempt_number
                if action == "return_error":
                    return None, result_val, state.attempt_number
                if action == "no_retry":
                    # Move on to the next sub-provider; this one would fail the same way.
                    excluded_subproviders.add(sub_provider)
                    break
                state.last_attempt_error_detail = result_val
                if action == "retry_immediately":
                    continue
                hint = _extract_retry_after(result_val)
                if hint is not None and (retry_after_hint is None or hint > retry_after_hint):
                    retry_after_hint = hint
                sweep_has_retryable_failure = True
                break

        state.sweep_retry_after = retry_after_hint
        self._hooks.logging.warning("All sub-providers for '%s' failed.", ctx.provider_name)
        if not sweep_has_retryable_failure:
            return "stop"  # every sub-provider failed non-retryably (or budget hit): no local re-sweep
        return "wait"

    async def _wait_before_retry(self, remaining_attempts: int) -> bool:
        """Sleep before the next round; ``False`` means stop retrying locally."""
        ctx = self._context
        state = self._state
        if remaining_attempts > 0 and not self._budget_exhausted():
            retry_after_hint = state.sweep_retry_after
            if retry_after_hint is None:
                retry_after_hint = _extract_retry_after(state.last_attempt_error_detail)
            state.sweep_retry_after = None
            if retry_after_hint is not None and retry_after_hint > RETRY_AFTER_SKIP_THRESHOLD_SECONDS:
                self._hooks.logging.warning(
                    "Retry-After %.1fs for model '%s' in provider '%s' exceeds %.0fs; "
                    "skipping local retries and moving to the next fallback model.",
                    retry_after_hint,
                    ctx.provider_model,
                    ctx.provider_name,
                    RETRY_AFTER_SKIP_THRESHOLD_SECONDS,
                )
                return False
            breaker = self.target.circuit_breaker
            snapshot = (
                ctx.upstream_routing_state.circuit_breaker_snapshot(ctx.provider_name or "unknown", breaker)
                if breaker is not None
                else None
            )
            if snapshot is not None and snapshot["state"] == "open":
                # The next round is skipped anyway, so waiting would only delay
                # the move to the next fallback model. Half-open still waits:
                # its next attempt may be let through as the probe.
                return True
            sleep_seconds = (
                retry_after_hint if retry_after_hint is not None and retry_after_hint > 0
                else _compute_retry_sleep_seconds(ctx.retry_delay, state.last_attempt_error_detail)
            )
            if sleep_seconds > 0:
                self._hooks.logging.info(
                    "RETRYING %s in %.2f seconds (source=%s)... %s attempts left.",
                    ctx.provider_model,
                    sleep_seconds,
                    "retry-after" if retry_after_hint is not None else "retry_delay+jitter",
                    remaining_attempts - 1,
                )
                if ctx.stop_on_client_disconnect:
                    if await _sleep_unless_client_disconnected(ctx.request, sleep_seconds, sleep=self._hooks.asyncio.sleep):
                        self._hooks.logging.info(
                            "Client disconnected while waiting to retry model '%s' for gateway model '%s'; "
                            "stopping the fallback chain.",
                            ctx.provider_model,
                            ctx.requested_model,
                        )
                        raise HTTPException(
                            status_code=CLIENT_CLOSED_REQUEST_STATUS_CODE,
                            detail="Request cancelled because client disconnected.",
                        )
                else:
                    await self._hooks.asyncio.sleep(sleep_seconds)
        return True


async def attempt_model_fallback_rule(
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
    make_llm_request_hook: object,
    asyncio_hook: object,
    logging_hook: object,
    classify_error_hook: object,
    resolve_provider_auth_material_hook: object,
) -> tuple[object | None, str | None, int]:
    """Attempt a single provider+model, optionally retrying.

    ``total_attempts_budget`` enforces a *chain-wide* cap on the number of
    upstream calls: every attempt (initial or retry, regular or sub-provider)
    decrements the budget. When the budget is exhausted, the function returns
    immediately with the last error so the caller does not advance to the next
    fallback model. ``None`` disables the cap (legacy behavior).

    With ``stop_on_client_disconnect`` the sleep between retries is cut short
    once the client disconnects and ``HTTPException(499)`` is raised.
    """
    hooks = AttemptHooks(
        make_llm_request=make_llm_request_hook,
        asyncio=asyncio_hook,
        logging=logging_hook,
        classify_error=classify_error_hook,
        resolve_provider_auth_material=resolve_provider_auth_material_hook,
    )
    provider_name = model_fallback_rule.get("provider")
    retry_count, retry_delay = normalize_retry_settings(
        model_fallback_rule.get("retry_count"),
        model_fallback_rule.get("retry_delay"),
    )
    # Use a per-provider proxy client when configured, otherwise the shared client.
    if provider_name and provider_name in proxy_http_clients:
        http_client = proxy_http_clients[provider_name]
    context = AttemptContext(
        request=request,
        http_client=http_client,
        providers_config=providers_config,
        requested_model=requested_model,
        request_body_json=request_body_json,
        model_fallback_rule=model_fallback_rule,
        is_streaming=is_streaming,
        attempt_label=attempt_label,
        provider_name=provider_name,
        provider_model=model_fallback_rule.get("model"),
        retry_count=retry_count,
        retry_delay=retry_delay,
        subproviders_ordering=model_fallback_rule.get("providers_order"),
        upstream_routing_state=upstream_routing_state,
        fallback_events_db=fallback_events_db,
        request_id=request_id,
        total_attempts_budget=total_attempts_budget,
        stop_after_context_overflow=stop_after_context_overflow,
        stop_on_client_disconnect=stop_on_client_disconnect,
        chat_accounting_handoff=chat_accounting_handoff,
        cost_rate_registry=cost_rate_registry,
        stream_observation_capacity=stream_observation_capacity,
        stream_event_max_bytes=stream_event_max_bytes,
        x_title=extract_request_x_title(request),
        latency_stats=latency_stats,
    )
    return await FallbackAttempt(context, hooks, attempt_number_start=attempt_number_start).run()
