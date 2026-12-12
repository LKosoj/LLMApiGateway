from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, UTC
from threading import Lock
from typing import Any, Iterable, Literal, Mapping

from llm_gateway_core.config.loader import (
    resolve_provider_api_key_value,
)
from llm_gateway_core.services.error_classifier import (
    classify_error,
    is_confirmed_upstream_overload_error,
    is_daily_quota_exhausted_error,
    parse_learned_limit_from_error,
    parse_quota_reset_at_from_error,
)
from llm_gateway_core.utils.api_keys import split_api_keys

KEYLESS_FINGERPRINT = "keyless"
DEFAULT_COOLDOWN_SECONDS = 600.0
PENALTY_DECAY_SECONDS = 300.0
DEFAULT_SESSION_AFFINITY_TTL_SECONDS = 3600.0
MAX_SESSION_AFFINITY_ENTRIES = 4096
# strategy=lkgp: the remembered target lives this long from the moment it changed.
LAST_GOOD_TTL_SECONDS = 1800.0
MAX_LAST_GOOD_ENTRIES = 4096
# strategy=least-used: look-back window of the per-pair request counter.
LEAST_USED_WINDOW_SECONDS = 3600.0
KeySelectionStrategy = Literal["round-robin", "fill-first", "priority"]

# Single 429 hits get a short transient cooldown. A second (or later) 429 hit
# for the same (provider, model, key) within RATE_LIMIT_HIT_WINDOW_SECONDS is
# an "exhaustion event"; exhaustion events are tracked over the trailing
# RATE_LIMIT_EXHAUSTION_WINDOW_SECONDS and drive the escalation ladder below.
RATE_LIMIT_TRANSIENT_COOLDOWN_SECONDS = 90.0
RATE_LIMIT_ESCALATION_LADDER_SECONDS: tuple[float, float, float, float] = (
    120.0,
    600.0,
    3600.0,
    86400.0,
)
RATE_LIMIT_HIT_WINDOW_SECONDS = 3600.0
RATE_LIMIT_EXHAUSTION_WINDOW_SECONDS = 86400.0
DAILY_QUOTA_MIN_COOLDOWN_SECONDS = 60.0
UPSTREAM_OVERLOAD_COOLDOWN_SECONDS = 15.0
COOLDOWN_CEILING_SECONDS = 86400.0

# Provider circuit breaker. A half-open probe whose verdict never arrives (a
# killed task, a skipped finalizer) is taken over by the next request after
# this many seconds instead of blocking the provider forever.
CIRCUIT_PROBE_TIMEOUT_SECONDS = 300.0
CIRCUIT_OPEN_REASON = "provider circuit breaker is open"
CIRCUIT_PROBE_BUSY_REASON = "provider circuit breaker is half-open: probe request in progress"
CircuitStateName = Literal["closed", "open", "half_open"]

# 401/403 is an access problem (revoked key, model not on the plan), not a
# transient upstream hiccup, so it is not classified as a temporary failure.
# It still gets a cooldown: without one the same rejected target stays first
# in the fallback chain and is re-attempted on every single request.
ACCESS_DENIED_STATUS_CODES = frozenset({401, 403})

ObservedLimitAxis = Literal["rpm", "rpd", "tpm", "tpd"]
ObservedLimitSource = Literal["header", "error_body"]


@dataclass(frozen=True)
class ObservedLimitEntry:
    """One upstream-reported quota reading for a single (provider, model, key) axis."""

    limit: int | None
    remaining: int | None
    reset_at_monotonic: float | None
    source: ObservedLimitSource
    observed_at: str


def fingerprint_api_key(api_key: str | None) -> str:
    if not api_key:
        return KEYLESS_FINGERPRINT
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class UpstreamQuotaLimits:
    rpm: int | None = None
    rpd: int | None = None
    tpm: int | None = None
    tpd: int | None = None
    max_concurrency: int | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "UpstreamQuotaLimits | None":
        if not isinstance(value, Mapping):
            return None

        def _positive_int(name: str) -> int | None:
            raw_value = value.get(name)
            if raw_value is None or raw_value == "":
                return None
            parsed = int(raw_value)
            if parsed <= 0:
                raise ValueError(f"{name} must be a positive integer")
            return parsed

        return cls(
            rpm=_positive_int("rpm"),
            rpd=_positive_int("rpd"),
            tpm=_positive_int("tpm"),
            tpd=_positive_int("tpd"),
            max_concurrency=_positive_int("max_concurrency"),
        )


@dataclass(frozen=True)
class CircuitBreakerSettings:
    """Per-provider breaker thresholds, passed on every call so config reloads apply at once."""

    failure_threshold: int
    window_seconds: float
    open_seconds: float

    @classmethod
    def from_config(cls, config: Any) -> "CircuitBreakerSettings | None":
        if config is None:
            return None
        return cls(
            failure_threshold=int(config.failure_threshold),
            window_seconds=float(config.window_seconds),
            open_seconds=float(config.open_seconds),
        )


@dataclass
class _CircuitState:
    state: CircuitStateName = "closed"
    # Monotonic timestamps of counted failures inside the sliding window.
    failures: deque[float] = field(default_factory=deque)
    open_until: float | None = None
    probe_started_at: float | None = None
    window_seconds: float = 0.0
    opened_count: int = 0
    last_opened_at: str | None = None
    last_failure: str | None = None


@dataclass(frozen=True)
class CircuitAdmission:
    allowed: bool
    probe: bool = False
    reason: str | None = None


def is_circuit_open_reason(detail: object) -> bool:
    """True for the skip reasons produced by an open/half-open provider breaker."""
    return str(detail).startswith("provider circuit breaker")


@dataclass(frozen=True)
class SelectedUpstreamKey:
    api_key: str | None
    fingerprint: str
    blocked_reason: str | None = None
    candidate_id: str | None = None

    @property
    def available(self) -> bool:
        return self.blocked_reason is None


@dataclass(frozen=True)
class UpstreamKeyCandidate:
    api_key: str | None
    order: int = 0
    priority: int = 0
    candidate_id: str | None = None

    @property
    def fingerprint(self) -> str:
        return fingerprint_api_key(self.api_key)


@dataclass
class _RuntimeState:
    health_status: str = "unknown"
    last_checked_at: str | None = None
    last_error: str | None = None
    cooldown_until: float | None = None
    penalty_score: float = 0.0
    penalty_updated_at: float = 0.0


@dataclass
class _AffinityBinding:
    fingerprint: str
    expires_at: float


@dataclass(frozen=True)
class _ManualPause:
    expires_at: float
    reason: str


class UpstreamConcurrencyLease:
    """One occupied upstream slot; releasing it twice is harmless."""

    def __init__(self, state: "UpstreamRoutingState", provider: str, fingerprint: str) -> None:
        self._state = state
        self._provider = provider
        self._fingerprint = fingerprint
        self._released = False

    def release(self) -> None:
        with self._state._lock:
            if self._released:
                return
            self._released = True
            ref = (self._provider, self._fingerprint)
            active = self._state._active_concurrency[ref]
            if active <= 1:
                self._state._active_concurrency.pop(ref, None)
            else:
                self._state._active_concurrency[ref] = active - 1


class UpstreamRoutingState:
    """In-memory upstream health/cooldown/quota tracker.

    All state lives in process memory (dicts/deques guarded by one lock) and
    is lost on restart; there is no persistence layer behind it.
    """

    def __init__(self, *, time_func: Any = time.time, monotonic_func: Any = time.monotonic) -> None:
        self._time_func = time_func
        self._monotonic_func = monotonic_func
        self._lock = Lock()
        self._states: dict[tuple[str, str, str], _RuntimeState] = {}
        self._request_windows: dict[tuple[str, str, str], deque[float]] = defaultdict(deque)
        self._token_windows: dict[tuple[str, str, str], deque[tuple[float, int]]] = defaultdict(deque)
        self._key_request_windows: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._key_token_windows: dict[tuple[str, str], deque[tuple[float, int]]] = defaultdict(deque)
        self._active_concurrency: dict[tuple[str, str], int] = defaultdict(int)
        self._manual_pauses: dict[tuple[str, str, str | None], _ManualPause] = {}
        self._round_robin_indexes: dict[tuple[str, str, tuple[str, ...]], int] = {}
        self._session_affinity: dict[tuple[str, str, str, str, str], _AffinityBinding] = {}
        # All 429 hits in the trailing hour, used to detect exhaustion events.
        self._rate_limit_hit_windows: dict[tuple[str, str, str], deque[float]] = defaultdict(deque)
        # Exhaustion events (>=2nd 429 hit within an hour) in the trailing 24h,
        # used to pick the escalation-ladder rung.
        self._exhaustion_windows: dict[tuple[str, str, str], deque[float]] = defaultdict(deque)
        self._observed_limits: dict[tuple[str, str, str], dict[ObservedLimitAxis, ObservedLimitEntry]] = {}
        # (provider, model) pairs that answered a forced ``tool_choice`` with a
        # rejection. Deliberately not keyed by upstream key: refusing to be told
        # it must call a tool is a property of the model/endpoint, not of the
        # credential used to reach it.
        self._forced_tool_choice_unsupported: set[tuple[str, str]] = set()
        # Output-token ceilings named by upstream rejections, keyed by
        # (provider, model), not by upstream key: the ceiling is a property of
        # the model/endpoint. In-memory only; the smallest ceiling seen wins.
        self._output_token_caps: dict[tuple[str, str], int] = {}
        # strategy=lkgp memory: (client scope, gateway model) -> (provider,
        # model, expires_at). LRU-bounded; in-memory only.
        self._last_good_targets: OrderedDict[
            tuple[str, str], tuple[str, str, float]
        ] = OrderedDict()
        # Circuit breaker per provider (not per model or key); only providers
        # with a ``circuit_breaker`` block ever get an entry.
        self._circuits: dict[str, _CircuitState] = {}

    def record_forced_tool_choice_unsupported(self, provider: str, model: str) -> None:
        """Remember that this model rejects a forced ``tool_choice``."""
        with self._lock:
            self._forced_tool_choice_unsupported.add((provider, model))

    def forced_tool_choice_unsupported(self, provider: str, model: str) -> bool:
        with self._lock:
            return (provider, model) in self._forced_tool_choice_unsupported

    def record_output_token_cap(self, provider: str, model: str, cap: int) -> int:
        """Remember the model's output-token ceiling; return the effective (smallest) one."""
        if cap <= 0:
            raise ValueError(f"output token cap must be positive, got {cap}")
        with self._lock:
            effective = min(self._output_token_caps.get((provider, model), cap), cap)
            self._output_token_caps[(provider, model)] = effective
            return effective

    def output_token_cap(self, provider: str, model: str) -> int | None:
        with self._lock:
            return self._output_token_caps.get((provider, model))

    def select_key(
        self,
        provider: str,
        model: str,
        api_keys: Iterable[str | None],
        *,
        limits: UpstreamQuotaLimits | None = None,
        key_limits: UpstreamQuotaLimits | None = None,
        strategy: KeySelectionStrategy = "round-robin",
        session_id: str | None = None,
        affinity_scope: str | None = None,
        session_affinity_ttl_seconds: float | None = None,
        pool_name: str = "default",
    ) -> SelectedUpstreamKey:
        keys = [key for key in api_keys if key]
        if not keys:
            keys = [None]
        candidates = [UpstreamKeyCandidate(api_key=key, order=index) for index, key in enumerate(keys)]
        return self.select_key_from_candidates(
            provider,
            model,
            candidates,
            limits=limits,
            key_limits=key_limits,
            strategy=strategy,
            session_id=session_id,
            affinity_scope=affinity_scope,
            session_affinity_ttl_seconds=session_affinity_ttl_seconds,
            pool_name=pool_name,
        )

    def select_key_from_candidates(
        self,
        provider: str,
        model: str,
        candidates: Iterable[UpstreamKeyCandidate],
        *,
        limits: UpstreamQuotaLimits | None = None,
        key_limits: UpstreamQuotaLimits | None = None,
        strategy: KeySelectionStrategy = "round-robin",
        session_id: str | None = None,
        affinity_scope: str | None = None,
        session_affinity_ttl_seconds: float | None = None,
        pool_name: str = "default",
    ) -> SelectedUpstreamKey:
        key_candidates = list(candidates)
        if not key_candidates:
            key_candidates = [UpstreamKeyCandidate(api_key=None)]
        if strategy not in {"round-robin", "fill-first", "priority"}:
            raise ValueError("strategy must be one of: round-robin, fill-first, priority")

        now = self._monotonic_func()
        available: list[tuple[float, UpstreamKeyCandidate]] = []
        blocked_reasons: list[str] = []
        with self._lock:
            for candidate in key_candidates:
                fingerprint = candidate.fingerprint
                ref = (provider, model, fingerprint)
                pause = self._active_pause(provider, fingerprint, model, now)
                if pause is not None:
                    blocked_reasons.append(f"{fingerprint}: manually paused")
                    continue
                state = self._state_for(ref)
                cooldown_remaining = self._cooldown_remaining(state, now)
                if cooldown_remaining is not None:
                    blocked_reasons.append(f"{fingerprint}: cooldown {cooldown_remaining:.0f}s")
                    continue
                quota_reason = self._quota_block_reason(ref, limits, now)
                if quota_reason:
                    blocked_reasons.append(f"{fingerprint}: {quota_reason}")
                    continue
                key_quota_reason = self._key_quota_block_reason(provider, fingerprint, key_limits, now)
                if key_quota_reason:
                    blocked_reasons.append(f"{fingerprint}: {key_quota_reason}")
                    continue
                available.append((self._decayed_penalty(state, now), candidate))

            if not available:
                reason = "; ".join(blocked_reasons) or "no upstream keys available"
                return SelectedUpstreamKey(None, KEYLESS_FINGERPRINT, reason)

            affinity_key = self._affinity_key(provider, model, pool_name, session_id, affinity_scope)
            if affinity_key is not None:
                binding = self._session_affinity.get(affinity_key)
                if binding is not None and binding.expires_at > now:
                    selected = self._candidate_by_fingerprint(available, binding.fingerprint)
                    if selected is not None:
                        self._session_affinity.pop(affinity_key, None)
                        self._session_affinity[affinity_key] = _AffinityBinding(
                            fingerprint=binding.fingerprint,
                            expires_at=now + self._normalized_affinity_ttl(session_affinity_ttl_seconds),
                        )
                        return self._selected_from_candidate(selected)
                elif binding is not None:
                    self._session_affinity.pop(affinity_key, None)

            selected = self._select_available_candidate(provider, model, available, strategy)
            result = self._selected_from_candidate(selected)
            if affinity_key is not None:
                self._session_affinity.pop(affinity_key, None)
                self._session_affinity[affinity_key] = _AffinityBinding(
                    fingerprint=result.fingerprint,
                    expires_at=now + self._normalized_affinity_ttl(session_affinity_ttl_seconds),
                )
                self._prune_session_affinity(now)
            return result

    def cooldown_remaining_seconds(
        self, provider: str, model: str, key_fingerprint: str
    ) -> float | None:
        """Return the remaining cooldown for ``(provider, model, key_fingerprint)``.

        Read-only: unlike most lookups here, this never creates a
        ``_RuntimeState`` entry for a ref that hasn't recorded anything yet,
        so probing candidates for a status report cannot inflate ``_states``.
        Returns ``None`` when there is no recorded state or no active cooldown.
        """
        ref = (provider, model, key_fingerprint)
        now = self._monotonic_func()
        with self._lock:
            state = self._states.get(ref)
            if state is None:
                return None
            return self._cooldown_remaining(state, now)

    def has_zero_remaining_quota_block(
        self, provider: str, model: str, key_fingerprint: str
    ) -> bool:
        """Return whether ``(provider, model, key_fingerprint)`` is currently
        blocked by an observed ``remaining == 0`` quota reading.

        Read-only, like :meth:`cooldown_remaining_seconds`: never creates
        state for a ref that hasn't recorded an observed limit yet.
        """
        now = self._monotonic_func()
        with self._lock:
            return self._observed_zero_remaining_block_reason(
                (provider, model, key_fingerprint), now
            ) is not None

    def record_attempt_start(
        self, provider: str, model: str, key_fingerprint: str, *,
        limits: UpstreamQuotaLimits | None = None,
        key_limits: UpstreamQuotaLimits | None = None,
    ) -> str | None:
        ref = (provider, model, key_fingerprint)
        now = self._monotonic_func()
        with self._lock:
            if self._active_pause(provider, key_fingerprint, model, now) is not None:
                return "upstream key is manually paused"
            model_blocked = self._quota_block_reason(ref, limits, now)
            if model_blocked:
                return model_blocked
            blocked = self._key_quota_block_reason(
                provider,
                key_fingerprint,
                key_limits,
                now,
                include_concurrency=False,
            )
            if blocked:
                return blocked
            self._request_windows[ref].append(now)
            self._trim_numeric_window(self._request_windows[ref], now, 86400.0)
            key_requests = self._key_request_windows[(provider, key_fingerprint)]
            key_requests.append(now)
            self._trim_numeric_window(key_requests, now, 86400.0)
            self._state_for(ref)

    def remember_last_good_target(
        self, memory_key: tuple[str, str], provider: str, model: str
    ) -> None:
        """Remember the target that last answered ``memory_key`` (strategy=lkgp).

        The TTL is absolute: a repeated success of the same target does not
        extend it, so the primary model gets a chance to come back.
        """
        now = self._monotonic_func()
        with self._lock:
            entry = self._last_good_targets.get(memory_key)
            if entry is not None and entry[2] > now and entry[:2] == (provider, model):
                self._last_good_targets.move_to_end(memory_key)
                return
            self._last_good_targets[memory_key] = (provider, model, now + LAST_GOOD_TTL_SECONDS)
            self._last_good_targets.move_to_end(memory_key)
            self._prune_last_good_targets(now)

    def last_good_target(self, memory_key: tuple[str, str]) -> tuple[str, str] | None:
        """The remembered ``(provider, model)`` for ``memory_key``, or ``None`` when absent or stale."""
        now = self._monotonic_func()
        with self._lock:
            entry = self._last_good_targets.get(memory_key)
            if entry is None:
                return None
            if entry[2] <= now:
                del self._last_good_targets[memory_key]
                return None
            self._last_good_targets.move_to_end(memory_key)
            return entry[0], entry[1]

    def request_counts(
        self, pairs: Iterable[tuple[str, str]], window_seconds: float
    ) -> dict[tuple[str, str], int]:
        """Attempts per ``(provider, model)`` in the last ``window_seconds``, summed over upstream keys."""
        wanted = set(pairs)
        counts = dict.fromkeys(wanted, 0)
        now = self._monotonic_func()
        with self._lock:
            # items(), not indexing: the windows are a defaultdict and a read must not add entries.
            for (provider, model, _fingerprint), window in self._request_windows.items():
                if (provider, model) in wanted:
                    counts[(provider, model)] += self._count_since(window, now, window_seconds)
        return counts

    def acquire_concurrency(
        self,
        provider: str,
        key_fingerprint: str,
        *,
        max_concurrency: int | None,
    ) -> UpstreamConcurrencyLease | None:
        """Atomically occupy a provider-key slot, including while the limit is off."""
        with self._lock:
            ref = (provider, key_fingerprint)
            if max_concurrency is not None and self._active_concurrency[ref] >= max_concurrency:
                return None
            self._active_concurrency[ref] += 1
            return UpstreamConcurrencyLease(self, provider, key_fingerprint)

    def record_tokens(self, provider: str, model: str, key_fingerprint: str, total_tokens: int | None) -> None:
        if not total_tokens or total_tokens <= 0:
            return
        ref = (provider, model, key_fingerprint)
        now = self._monotonic_func()
        with self._lock:
            self._token_windows[ref].append((now, int(total_tokens)))
            self._trim_token_window(self._token_windows[ref], now, 86400.0)
            key_tokens = self._key_token_windows[(provider, key_fingerprint)]
            key_tokens.append((now, int(total_tokens)))
            self._trim_token_window(key_tokens, now, 86400.0)
            self._state_for(ref)

    def pause_key(
        self, provider: str, key_fingerprint: str, *, model: str | None,
        duration_seconds: int, reason: str,
    ) -> None:
        with self._lock:
            self._manual_pauses[(provider, key_fingerprint, model)] = _ManualPause(
                self._monotonic_func() + duration_seconds, reason,
            )

    def resume_key(self, provider: str, key_fingerprint: str, *, model: str | None) -> None:
        with self._lock:
            self._manual_pauses.pop((provider, key_fingerprint, model), None)

    def clear_cooldown(self, provider: str, key_fingerprint: str, *, model: str | None) -> int:
        """Drop the active cooldown of a key; ``model=None`` covers every model of the key.

        Returns how many targets had a cooldown. Penalty, error history and the
        rate-limit ladder stay: only the wait is lifted.
        """
        cleared = 0
        now = self._monotonic_func()
        with self._lock:
            for (state_provider, state_model, fingerprint), state in self._states.items():
                if state_provider != provider or fingerprint != key_fingerprint:
                    continue
                if model is not None and state_model != model:
                    continue
                if self._cooldown_remaining(state, now) is not None:
                    state.cooldown_until = None
                    cleared += 1
        return cleared

    def get_manual_pauses(self) -> list[dict[str, Any]]:
        now = self._monotonic_func()
        with self._lock:
            self._expire_manual_pauses(now)
            return [
                {
                    "provider": provider, "upstream_key_fingerprint": fingerprint,
                    "model": model, "reason": pause.reason,
                    "remaining_seconds": max(0, int(pause.expires_at - now)),
                }
                for (provider, fingerprint, model), pause in self._manual_pauses.items()
            ]

    def _expire_manual_pauses(self, now: float) -> None:
        for ref, pause in list(self._manual_pauses.items()):
            if pause.expires_at <= now:
                del self._manual_pauses[ref]

    def _active_pause(
        self, provider: str, fingerprint: str, model: str, now: float,
    ) -> _ManualPause | None:
        for scope in (None, model):
            ref = (provider, fingerprint, scope)
            pause = self._manual_pauses.get(ref)
            if pause is not None:
                if pause.expires_at > now:
                    return pause
                del self._manual_pauses[ref]
        return None

    def _key_quota_block_reason(
        self,
        provider: str,
        fingerprint: str,
        limits: UpstreamQuotaLimits | None,
        now: float,
        *,
        include_concurrency: bool = True,
    ) -> str | None:
        if limits is None:
            return None
        ref = (provider, fingerprint)
        if (
            include_concurrency
            and limits.max_concurrency is not None
            and self._active_concurrency[ref] >= limits.max_concurrency
        ):
            return "shared key max concurrency reached"
        requests = self._key_request_windows[ref]
        tokens = self._key_token_windows[ref]
        self._trim_numeric_window(requests, now, 86400.0)
        self._trim_token_window(tokens, now, 86400.0)
        for axis, seconds in (("rpm", 60.0), ("rpd", 86400.0), ("tpm", 60.0), ("tpd", 86400.0)):
            limit = getattr(limits, axis)
            if limit is None:
                continue
            used = (self._count_since(requests, now, seconds) if axis.startswith("r")
                    else self._tokens_since(tokens, now, seconds))
            if used >= limit:
                return f"shared key {axis} quota exhausted"
        return None

    def record_success(self, provider: str, model: str, key_fingerprint: str) -> None:
        self.mark_health(provider, model, key_fingerprint, "healthy", None)

    def record_failure(
        self,
        provider: str,
        model: str,
        key_fingerprint: str,
        error_detail: object,
        *,
        temporary: bool,
        apply_penalty: bool,
        retry_after: float | None = None,
        retry_after_floor_seconds: float | None = None,
    ) -> bool:
        """Record an upstream failure and, if temporary, set a cooldown.

        ``retry_after`` is the legacy override: for temporary failures that
        are neither a 429 nor a daily-quota exhaustion it still replaces the
        default cooldown outright, unchanged from prior behavior.

        ``retry_after_floor_seconds`` only applies to the 429/daily-quota and
        confirmed-overload branches below: it is a *floor* on the
        escalation-ladder or short overload cooldown (never shortens it) and
        an *override* of the daily-quota until-next-UTC-midnight calculation.

        A plain (non-429) temporary failure -- 5xx, timeout, connection error
        -- still sets a cooldown here so *future* requests skip this key, but
        it is not a rate-limit block: this method returns ``True`` only for a
        429/rate-limit failure (daily-quota exhaustion is a subset of that),
        signaling that the caller should switch upstream keys immediately for
        the *current* request. It returns ``False`` for any other outcome,
        including ``temporary=False``.

        A 401/403 arrives with ``temporary=False`` -- access denial is not a
        transient upstream fault -- yet it also gets the default cooldown, so
        a target the upstream refuses to serve stops being re-attempted on
        every request until the cooldown expires.
        """
        now = self._monotonic_func()
        status_code = getattr(error_detail, "status_code", None)
        access_denied = status_code in ACCESS_DENIED_STATUS_CODES
        health_status = "invalid" if access_denied else "error"
        rate_limited = False
        with self._lock:
            ref = (provider, model, key_fingerprint)
            state = self._state_for(ref)
            state.health_status = health_status
            state.last_checked_at = self._utc_now_iso()
            state.last_error = str(error_detail)[:500] if error_detail else None
            if temporary:
                error_type = classify_error(error_detail)
                rate_limited = error_type == "http_429"
                daily_quota = rate_limited and is_daily_quota_exhausted_error(error_detail)
                overload = not daily_quota and is_confirmed_upstream_overload_error(error_detail)
                reset_in_seconds = (
                    self._seconds_until_quota_reset(error_detail) if rate_limited else None
                )
                if reset_in_seconds is not None:
                    # The upstream named when its quota comes back: wait exactly
                    # that long instead of guessing with the escalation ladder.
                    cooldown_seconds = min(reset_in_seconds, COOLDOWN_CEILING_SECONDS)
                elif daily_quota:
                    cooldown_seconds = min(
                        self._daily_quota_cooldown_seconds(retry_after_floor_seconds),
                        COOLDOWN_CEILING_SECONDS,
                    )
                elif overload:
                    retry_after_floor = (
                        retry_after_floor_seconds
                        if retry_after_floor_seconds and retry_after_floor_seconds > 0
                        else 0.0
                    )
                    cooldown_seconds = min(
                        max(UPSTREAM_OVERLOAD_COOLDOWN_SECONDS, retry_after_floor),
                        COOLDOWN_CEILING_SECONDS,
                    )
                elif rate_limited:
                    active_cooldown = self._cooldown_remaining(state, now)
                    if active_cooldown is not None:
                        # A 429 that lands while this key is already cooling
                        # down belongs to the same rate-limit episode (an
                        # in-flight retry or a concurrent request), not to a
                        # fresh exhaustion, so it must not climb the ladder.
                        retry_after_floor = (
                            retry_after_floor_seconds
                            if retry_after_floor_seconds and retry_after_floor_seconds > 0
                            else 0.0
                        )
                        cooldown_seconds = min(
                            max(active_cooldown, retry_after_floor),
                            COOLDOWN_CEILING_SECONDS,
                        )
                    else:
                        cooldown_seconds = min(
                            self._rate_limit_ladder_cooldown_seconds(ref, now, retry_after_floor_seconds),
                            COOLDOWN_CEILING_SECONDS,
                        )
                else:
                    cooldown_seconds = DEFAULT_COOLDOWN_SECONDS
                    if retry_after is not None:
                        try:
                            retry_after_seconds = float(retry_after)
                        except (TypeError, ValueError):
                            retry_after_seconds = 0.0
                        if retry_after_seconds > 0:
                            cooldown_seconds = retry_after_seconds
                state.cooldown_until = max(state.cooldown_until or 0, now + cooldown_seconds)
                if rate_limited and not overload:
                    self._maybe_learn_limit_from_error(ref, error_detail)
            elif access_denied:
                state.cooldown_until = max(state.cooldown_until or 0, now + DEFAULT_COOLDOWN_SECONDS)
            if apply_penalty and temporary:
                state.penalty_score = min(100.0, self._decayed_penalty(state, now) + 25.0)
                state.penalty_updated_at = now
        return rate_limited

    def _rate_limit_ladder_cooldown_seconds(
        self,
        ref: tuple[str, str, str],
        now: float,
        retry_after_floor_seconds: float | None,
    ) -> float:
        """Single 429 hit -> transient cooldown; repeat hits climb the ladder.

        A hit is an "exhaustion event" once it is the 2nd-or-later 429 for
        this (provider, model, key) within the trailing hour. Exhaustion
        events are tracked over a trailing 24h window and pick the ladder
        rung by their count. ``retry_after_floor_seconds`` is a floor, not an
        override, on whichever cooldown results. Only called when the key is
        not already cooling down: a 429 during an active cooldown is not a hit.
        """
        hits = self._rate_limit_hit_windows[ref]
        hits.append(now)
        self._trim_numeric_window(hits, now, RATE_LIMIT_HIT_WINDOW_SECONDS)

        if len(hits) >= 2:
            exhaustion_events = self._exhaustion_windows[ref]
            exhaustion_events.append(now)
            self._trim_numeric_window(exhaustion_events, now, RATE_LIMIT_EXHAUSTION_WINDOW_SECONDS)
            ladder_index = min(
                len(exhaustion_events) - 1,
                len(RATE_LIMIT_ESCALATION_LADDER_SECONDS) - 1,
            )
            base_cooldown = RATE_LIMIT_ESCALATION_LADDER_SECONDS[ladder_index]
        else:
            base_cooldown = RATE_LIMIT_TRANSIENT_COOLDOWN_SECONDS

        floor = retry_after_floor_seconds if retry_after_floor_seconds and retry_after_floor_seconds > 0 else 0.0
        return max(base_cooldown, floor)

    def _seconds_until_quota_reset(self, error_detail: object) -> float | None:
        reset_at = parse_quota_reset_at_from_error(error_detail)
        if reset_at is None:
            return None
        seconds = reset_at.timestamp() - self._time_func()
        return seconds if seconds > 0 else None

    def _daily_quota_cooldown_seconds(self, retry_after_floor_seconds: float | None) -> float:
        if retry_after_floor_seconds is not None and retry_after_floor_seconds > 0:
            return retry_after_floor_seconds
        return self._seconds_until_next_utc_midnight()

    def _seconds_until_next_utc_midnight(self) -> float:
        now_wall = datetime.fromtimestamp(self._time_func(), tz=UTC)
        next_midnight = (now_wall + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        seconds = (next_midnight - now_wall).total_seconds()
        return max(DAILY_QUOTA_MIN_COOLDOWN_SECONDS, seconds)

    def _maybe_learn_limit_from_error(self, ref: tuple[str, str, str], error_detail: object) -> None:
        learned = parse_learned_limit_from_error(error_detail)
        if learned is None:
            return
        axis, limit_value = learned
        self._record_observed_limit_locked(
            ref,
            axis,
            limit=limit_value,
            remaining=None,
            reset_at_monotonic=None,
            source="error_body",
        )

    def record_observed_limit(
        self,
        provider: str,
        model: str,
        key_fingerprint: str,
        axis: ObservedLimitAxis,
        *,
        limit: int | None,
        remaining: int | None,
        reset_at_monotonic: float | None,
        source: ObservedLimitSource,
    ) -> None:
        """Record an upstream-observed quota reading for one axis.

        ``header`` readings are precise and always replace whatever was
        stored for that axis (including a prior header reading, which may
        raise the limit). ``error_body`` readings never replace a ``header``
        reading, and only replace a prior ``error_body`` reading when no
        limit was stored yet or the new limit is strictly lower (more
        conservative).
        """
        with self._lock:
            self._record_observed_limit_locked(
                (provider, model, key_fingerprint),
                axis,
                limit=limit,
                remaining=remaining,
                reset_at_monotonic=reset_at_monotonic,
                source=source,
            )

    def _record_observed_limit_locked(
        self,
        ref: tuple[str, str, str],
        axis: ObservedLimitAxis,
        *,
        limit: int | None,
        remaining: int | None,
        reset_at_monotonic: float | None,
        source: ObservedLimitSource,
    ) -> None:
        axis_map = self._observed_limits.setdefault(ref, {})
        existing = axis_map.get(axis)
        if source == "error_body" and existing is not None:
            if existing.source == "header":
                return
            if existing.limit is not None and (limit is None or limit >= existing.limit):
                return
        axis_map[axis] = ObservedLimitEntry(
            limit=limit,
            remaining=remaining,
            reset_at_monotonic=reset_at_monotonic,
            source=source,
            observed_at=self._utc_now_iso(),
        )

    def mark_health(
        self,
        provider: str,
        model: str,
        key_fingerprint: str,
        health_status: str,
        last_error: str | None,
    ) -> None:
        with self._lock:
            ref = (provider, model, key_fingerprint)
            state = self._state_for(ref)
            state.health_status = health_status
            state.last_checked_at = self._utc_now_iso()
            state.last_error = last_error[:500] if last_error else None
            if health_status == "healthy":
                state.cooldown_until = None
                # A served request or a passed health check ends the rate-limit
                # episode: the next 429 starts the ladder from scratch.
                self._rate_limit_hit_windows.pop(ref, None)
                self._exhaustion_windows.pop(ref, None)
                now = self._monotonic_func()
                state.penalty_score = max(0.0, self._decayed_penalty(state, now) - 10.0)
                state.penalty_updated_at = now

    def order_rules_by_penalty(
        self,
        rules: list[dict[str, Any]],
        providers_config: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        now = self._monotonic_func()

        def _rule_penalty(index_and_rule: tuple[int, dict[str, Any]]) -> tuple[float, int]:
            index, rule = index_and_rule
            provider = rule.get("provider")
            model = rule.get("model")
            if not isinstance(provider, str) or not isinstance(model, str):
                return 0.0, index
            provider_config = providers_config.get(provider)
            fingerprints = self._fingerprints_for_rule(provider_config, rule)
            with self._lock:
                penalties = [
                    self._decayed_penalty(self._state_for((provider, model, fingerprint)), now)
                    for fingerprint in fingerprints
                ]
            return (min(penalties) if penalties else 0.0), index

        return [rule for _index, rule in sorted(enumerate(rules), key=_rule_penalty)]

    def circuit_admit(self, provider: str, settings: CircuitBreakerSettings) -> CircuitAdmission:
        """Decide whether a request may go to ``provider``; at most one probe when half-open."""
        now = self._monotonic_func()
        with self._lock:
            circuit = self._circuits.setdefault(provider, _CircuitState())
            circuit.window_seconds = settings.window_seconds
            if circuit.state == "open":
                assert circuit.open_until is not None
                remaining = circuit.open_until - now
                if remaining > 0:
                    return CircuitAdmission(
                        allowed=False,
                        reason=f"{CIRCUIT_OPEN_REASON} (retry in {math.ceil(remaining)}s)",
                    )
                circuit.state = "half_open"
                circuit.probe_started_at = None
            if circuit.state == "half_open":
                started = circuit.probe_started_at
                if started is None or now - started >= CIRCUIT_PROBE_TIMEOUT_SECONDS:
                    circuit.probe_started_at = now
                    return CircuitAdmission(allowed=True, probe=True)
                return CircuitAdmission(allowed=False, reason=CIRCUIT_PROBE_BUSY_REASON)
            return CircuitAdmission(allowed=True)

    def circuit_release_probe(self, provider: str) -> None:
        """Free the half-open probe slot when the probe produced no verdict."""
        with self._lock:
            circuit = self._circuits.get(provider)
            if circuit is not None and circuit.state == "half_open":
                circuit.probe_started_at = None

    def circuit_record(
        self,
        provider: str,
        settings: CircuitBreakerSettings,
        *,
        failed: bool,
        probe: bool,
        success: bool = False,
        error_detail: object | None = None,
    ) -> None:
        """Record one attempt outcome; ``failed`` means a counted availability failure."""
        now = self._monotonic_func()
        with self._lock:
            circuit = self._circuits.setdefault(provider, _CircuitState())
            circuit.window_seconds = settings.window_seconds
            if probe:
                if circuit.state != "half_open":
                    return
                if success:
                    circuit.state = "closed"
                    circuit.failures.clear()
                    circuit.open_until = None
                    circuit.probe_started_at = None
                elif failed:
                    circuit.last_failure = str(error_detail)[:200]
                    self._circuit_open_locked(circuit, settings, now)
                else:
                    # Not an availability verdict (429, 4xx, model behaviour):
                    # keep probing instead of closing on a non-answer.
                    circuit.probe_started_at = None
                return
            if circuit.state != "closed" or not failed:
                return
            circuit.failures.append(now)
            self._trim_numeric_window(circuit.failures, now, settings.window_seconds)
            circuit.last_failure = str(error_detail)[:200]
            if len(circuit.failures) >= settings.failure_threshold:
                self._circuit_open_locked(circuit, settings, now)

    def _circuit_open_locked(self, circuit: _CircuitState, settings: CircuitBreakerSettings, now: float) -> None:
        circuit.state = "open"
        circuit.open_until = now + settings.open_seconds
        circuit.probe_started_at = None
        circuit.failures.clear()
        circuit.opened_count += 1
        circuit.last_opened_at = self._utc_now_iso()

    def _circuit_effective_state(self, circuit: _CircuitState, now: float) -> CircuitStateName:
        if circuit.state == "open" and circuit.open_until is not None and now >= circuit.open_until:
            return "half_open"
        return circuit.state

    def reset_circuit(self, provider: str) -> bool:
        """Close the provider's breaker and forget its counted failures.

        Returns False when the provider has no breaker state yet.
        """
        with self._lock:
            circuit = self._circuits.get(provider)
            if circuit is None:
                return False
            circuit.state = "closed"
            circuit.failures.clear()
            circuit.open_until = None
            circuit.probe_started_at = None
            return True

    def circuit_remaining_seconds(self, provider: str) -> float | None:
        """Seconds until the breaker may let a probe through; None when closed or unknown."""
        now = self._monotonic_func()
        with self._lock:
            circuit = self._circuits.get(provider)
            if circuit is None:
                return None
            effective = self._circuit_effective_state(circuit, now)
            if effective == "closed":
                return None
            if effective == "half_open":
                return 1.0
            return max(0.0, (circuit.open_until or now) - now)

    def circuit_breaker_snapshot(
        self, provider: str, settings: CircuitBreakerSettings | None
    ) -> dict[str, Any] | None:
        """Read-only breaker view for status/topology; None when the provider has no breaker."""
        if settings is None:
            return None
        now = self._monotonic_func()
        with self._lock:
            circuit = self._circuits.get(provider)
            if circuit is None:
                state: CircuitStateName = "closed"
                remaining = 0.0
                recent = 0
                opened_count = 0
                last_opened_at = None
                last_failure = None
            else:
                state = self._circuit_effective_state(circuit, now)
                remaining = max(0.0, (circuit.open_until or now) - now) if state == "open" else 0.0
                recent = self._count_since(circuit.failures, now, settings.window_seconds)
                opened_count = circuit.opened_count
                last_opened_at = circuit.last_opened_at
                last_failure = circuit.last_failure
            return {
                "state": state,
                "open_remaining_seconds": round(remaining, 2),
                "recent_failures": recent,
                "failure_threshold": settings.failure_threshold,
                "window_seconds": settings.window_seconds,
                "open_seconds": settings.open_seconds,
                "opened_count": opened_count,
                "last_opened_at": last_opened_at,
                "last_failure": last_failure,
            }

    def get_status_rows(self) -> list[dict[str, Any]]:
        now = self._monotonic_func()
        with self._lock:
            rows = []
            refs = (
                set(self._states)
                | set(self._request_windows)
                | set(self._token_windows)
                | set(self._rate_limit_hit_windows)
                | set(self._exhaustion_windows)
                | set(self._observed_limits)
            )
            for provider, model, key_fingerprint in sorted(refs):
                ref = (provider, model, key_fingerprint)
                state = self._state_for(ref)
                exhaustion_events = self._exhaustion_windows.get(ref)
                if exhaustion_events:
                    self._trim_numeric_window(exhaustion_events, now, RATE_LIMIT_EXHAUSTION_WINDOW_SECONDS)
                rows.append(
                    {
                        "provider": provider,
                        "model": model,
                        "upstream_key_fingerprint": key_fingerprint,
                        "health_status": state.health_status,
                        "last_checked_at": state.last_checked_at,
                        "last_error": state.last_error,
                        "cooldown_remaining_seconds": self._cooldown_remaining(state, now) or 0.0,
                        "penalty_score": round(self._decayed_penalty(state, now), 2),
                        "requests_last_minute": self._count_since(self._request_windows[ref], now, 60.0),
                        "requests_last_day": self._count_since(self._request_windows[ref], now, 86400.0),
                        "tokens_last_minute": self._tokens_since(self._token_windows[ref], now, 60.0),
                        "tokens_last_day": self._tokens_since(self._token_windows[ref], now, 86400.0),
                        "cooldown_escalation_level": len(exhaustion_events) if exhaustion_events else 0,
                        "observed_limits": self._observed_limits_snapshot(ref, now),
                        # Read directly: the lock is already held here and is
                        # not reentrant, so the public getter would deadlock.
                        "forced_tool_choice_unsupported": (provider, model)
                        in self._forced_tool_choice_unsupported,
                        "learned_output_token_cap": self._output_token_caps.get((provider, model)),
                        **self._circuit_status_fields(provider, now),
                    }
                )
            return rows

    def _circuit_status_fields(self, provider: str, now: float) -> dict[str, Any]:
        # Called with the lock held: reads the dict directly.
        circuit = self._circuits.get(provider)
        if circuit is None:
            return {
                "circuit_state": None,
                "circuit_open_remaining_seconds": 0.0,
                "circuit_recent_failures": 0,
            }
        state = self._circuit_effective_state(circuit, now)
        return {
            "circuit_state": state,
            "circuit_open_remaining_seconds": (
                round(max(0.0, (circuit.open_until or now) - now), 2) if state == "open" else 0.0
            ),
            "circuit_recent_failures": self._count_since(circuit.failures, now, circuit.window_seconds),
        }

    def _observed_limits_snapshot(self, ref: tuple[str, str, str], now: float) -> dict[str, dict[str, Any]]:
        axis_map = self._observed_limits.get(ref)
        if not axis_map:
            return {}
        snapshot: dict[str, dict[str, Any]] = {}
        for axis, entry in axis_map.items():
            reset_in_seconds = None
            if entry.reset_at_monotonic is not None:
                reset_in_seconds = entry.reset_at_monotonic - now
            snapshot[axis] = {
                "limit": entry.limit,
                "remaining": entry.remaining,
                "reset_in_seconds": reset_in_seconds,
                "source": entry.source,
                "observed_at": entry.observed_at,
            }
        return snapshot

    def key_fingerprints_for_rule(self, provider_config: Any, rule: Mapping[str, Any]) -> list[str]:
        """Fingerprints of the upstream keys a fallback rule can use."""
        return self._fingerprints_for_rule(provider_config, rule)

    def _fingerprints_for_rule(self, provider_config: Any, rule: Mapping[str, Any]) -> list[str]:
        if provider_config is None:
            return [KEYLESS_FINGERPRINT]
        pool_name = rule.get("upstream_key_pool")
        try:
            if isinstance(pool_name, str) and pool_name.strip():
                pool_fingerprints = self._fingerprints_for_provider_key_pool(provider_config, pool_name.strip())
                return pool_fingerprints

            resolved = resolve_provider_api_key_value(getattr(provider_config, "apikey", None))
        except Exception:
            return [KEYLESS_FINGERPRINT]
        keys = split_api_keys(resolved)
        if not keys:
            return [KEYLESS_FINGERPRINT]
        return [fingerprint_api_key(key) for key in keys]

    def _fingerprints_for_provider_key_pool(self, provider_config: Any, pool_name: str) -> list[str]:
        pools = getattr(provider_config, "upstream_key_pools", None)
        if not isinstance(pools, Mapping):
            return []
        pool = pools.get(pool_name)
        if pool is None:
            return []
        fingerprints: list[str] = []
        keys = getattr(pool, "keys", None)
        if not isinstance(keys, list):
            return fingerprints
        for key_spec in keys:
            if getattr(key_spec, "enabled", True) is False:
                continue
            resolved = resolve_provider_api_key_value(getattr(key_spec, "apikey", None))
            for api_key in split_api_keys(resolved):
                fingerprint = fingerprint_api_key(api_key)
                if fingerprint not in fingerprints:
                    fingerprints.append(fingerprint)
        return fingerprints

    def _affinity_key(
        self,
        provider: str,
        model: str,
        pool_name: str,
        session_id: str | None,
        affinity_scope: str | None,
    ) -> tuple[str, str, str, str, str] | None:
        if not session_id:
            return None
        normalized_session_id = session_id.strip()
        if not normalized_session_id:
            return None
        normalized_scope = affinity_scope.strip() if isinstance(affinity_scope, str) else "default"
        if not normalized_scope:
            normalized_scope = "default"
        return provider, model, pool_name, normalized_scope, normalized_session_id

    def _normalized_affinity_ttl(self, value: float | None) -> float:
        if value is None:
            return DEFAULT_SESSION_AFFINITY_TTL_SECONDS
        return max(1.0, float(value))

    def _prune_session_affinity(self, now: float) -> None:
        expired = [key for key, binding in self._session_affinity.items() if binding.expires_at <= now]
        for key in expired:
            self._session_affinity.pop(key, None)
        while len(self._session_affinity) > MAX_SESSION_AFFINITY_ENTRIES:
            oldest_key = next(iter(self._session_affinity))
            self._session_affinity.pop(oldest_key, None)

    def _prune_last_good_targets(self, now: float) -> None:
        expired = [key for key, entry in self._last_good_targets.items() if entry[2] <= now]
        for key in expired:
            del self._last_good_targets[key]
        while len(self._last_good_targets) > MAX_LAST_GOOD_ENTRIES:
            self._last_good_targets.popitem(last=False)

    def _candidate_by_fingerprint(
        self,
        available: list[tuple[float, UpstreamKeyCandidate]],
        fingerprint: str,
    ) -> UpstreamKeyCandidate | None:
        for _penalty, candidate in available:
            if candidate.fingerprint == fingerprint:
                return candidate
        return None

    def _selected_from_candidate(self, candidate: UpstreamKeyCandidate) -> SelectedUpstreamKey:
        return SelectedUpstreamKey(
            candidate.api_key,
            candidate.fingerprint,
            candidate_id=candidate.candidate_id,
        )

    def _select_available_candidate(
        self,
        provider: str,
        model: str,
        available: list[tuple[float, UpstreamKeyCandidate]],
        strategy: KeySelectionStrategy,
    ) -> UpstreamKeyCandidate:
        if strategy == "fill-first":
            return min(available, key=lambda item: (item[1].order, item[1].fingerprint))[1]

        if strategy == "priority":
            highest_priority = max(candidate.priority for _penalty, candidate in available)
            available = [
                (penalty, candidate)
                for penalty, candidate in available
                if candidate.priority == highest_priority
            ]

        available.sort(key=lambda item: (item[0], item[1].order, item[1].fingerprint))
        best_penalty = available[0][0]
        best_candidates = [item for item in available if item[0] == best_penalty]
        pool_key = (provider, model, tuple(item[1].fingerprint for item in best_candidates))
        index = self._round_robin_indexes.get(pool_key, 0) % len(best_candidates)
        self._round_robin_indexes[pool_key] = (index + 1) % len(best_candidates)
        return best_candidates[index][1]

    def _state_for(self, ref: tuple[str, str, str]) -> _RuntimeState:
        state = self._states.get(ref)
        if state is None:
            state = _RuntimeState()
            self._states[ref] = state
        return state

    def _effective_limit(
        self,
        ref: tuple[str, str, str],
        axis: ObservedLimitAxis,
        configured: int | None,
    ) -> int | None:
        """Tighter of the configured limit and this key's observed limit for ``axis``."""
        observed_entry = self._observed_limits.get(ref, {}).get(axis)
        observed_limit = observed_entry.limit if observed_entry is not None else None
        if configured is None:
            return observed_limit
        if observed_limit is None:
            return configured
        return min(configured, observed_limit)

    def _observed_zero_remaining_block_reason(
        self, ref: tuple[str, str, str], now: float
    ) -> str | None:
        """Block a key whose latest observed reading has zero remaining quota.

        Only blocks while the reported reset time is known and still in the
        future; an unknown or already-past reset does not block, since the
        provider may have already replenished the quota.
        """
        axis_map = self._observed_limits.get(ref)
        if not axis_map:
            return None
        for axis, entry in axis_map.items():
            if entry.remaining != 0:
                continue
            if entry.reset_at_monotonic is None or entry.reset_at_monotonic <= now:
                continue
            return f"quota {axis} exhausted ({entry.source})"
        return None

    def _quota_block_reason(
        self,
        ref: tuple[str, str, str],
        limits: UpstreamQuotaLimits | None,
        now: float,
    ) -> str | None:
        zero_remaining_reason = self._observed_zero_remaining_block_reason(ref, now)
        if zero_remaining_reason is not None:
            return zero_remaining_reason

        effective_rpm = self._effective_limit(ref, "rpm", limits.rpm if limits else None)
        effective_rpd = self._effective_limit(ref, "rpd", limits.rpd if limits else None)
        effective_tpm = self._effective_limit(ref, "tpm", limits.tpm if limits else None)
        effective_tpd = self._effective_limit(ref, "tpd", limits.tpd if limits else None)
        if (
            effective_rpm is None
            and effective_rpd is None
            and effective_tpm is None
            and effective_tpd is None
        ):
            return None

        requests = self._request_windows[ref]
        tokens = self._token_windows[ref]
        self._trim_numeric_window(requests, now, 86400.0)
        self._trim_token_window(tokens, now, 86400.0)
        if effective_rpm is not None and self._count_since(requests, now, 60.0) >= effective_rpm:
            return "rpm quota exhausted"
        if effective_rpd is not None and self._count_since(requests, now, 86400.0) >= effective_rpd:
            return "rpd quota exhausted"
        if effective_tpm is not None and self._tokens_since(tokens, now, 60.0) >= effective_tpm:
            return "tpm quota exhausted"
        if effective_tpd is not None and self._tokens_since(tokens, now, 86400.0) >= effective_tpd:
            return "tpd quota exhausted"
        return None

    def _cooldown_remaining(self, state: _RuntimeState, now: float) -> float | None:
        if state.cooldown_until is None:
            return None
        remaining = state.cooldown_until - now
        if remaining <= 0:
            state.cooldown_until = None
            return None
        return remaining

    def _decayed_penalty(self, state: _RuntimeState, now: float) -> float:
        if state.penalty_score <= 0:
            return 0.0
        elapsed = max(0.0, now - state.penalty_updated_at)
        if elapsed <= 0:
            return state.penalty_score
        remaining = max(0.0, state.penalty_score - (elapsed / PENALTY_DECAY_SECONDS) * 25.0)
        if remaining == 0:
            state.penalty_score = 0.0
        return remaining

    def _trim_numeric_window(self, values: deque[float], now: float, seconds: float) -> None:
        cutoff = now - seconds
        while values and values[0] < cutoff:
            values.popleft()

    def _trim_token_window(self, values: deque[tuple[float, int]], now: float, seconds: float) -> None:
        cutoff = now - seconds
        while values and values[0][0] < cutoff:
            values.popleft()

    def _count_since(self, values: deque[float], now: float, seconds: float) -> int:
        cutoff = now - seconds
        return sum(1 for timestamp in values if timestamp >= cutoff)

    def _tokens_since(self, values: deque[tuple[float, int]], now: float, seconds: float) -> int:
        cutoff = now - seconds
        return sum(tokens for timestamp, tokens in values if timestamp >= cutoff)

    def _utc_now_iso(self) -> str:
        return datetime.fromtimestamp(self._time_func(), tz=UTC).isoformat()


def upstream_limits_for_model(provider_config: Any, model: str) -> UpstreamQuotaLimits | None:
    models_metadata = getattr(provider_config, "models", None)
    if not isinstance(models_metadata, Mapping):
        return None
    model_metadata = models_metadata.get(model)
    if not isinstance(model_metadata, Mapping):
        return None
    return UpstreamQuotaLimits.from_mapping(model_metadata.get("upstream_limits"))
