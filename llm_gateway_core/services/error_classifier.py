"""Error-signal classification and fallback-chain message helpers.

Split out of ``api/v1/chat.py`` to shrink the router module. These helpers
are pure: they only consume strings/dicts/payloads and do not touch the
request, DB, or any FastAPI state. Kept in one place because they all feed
the same pipeline — upstream error_detail → classified error_type →
human-readable summary for the fallback log.
"""
from __future__ import annotations

import copy
import json
import logging
import re
from datetime import datetime, timedelta, timezone

from ..config.settings import settings
from ..utils.log_redaction import redact_payload_for_log
from ..utils.text_sanitize import sanitize_payload
from .tool_schema_normalizer import normalize_openai_tools


CONTEXT_OVERFLOW_ERROR_CODE_PATTERNS = (
    "context_length_exceeded",
    "context_window_exceeded",
    "prompt_too_long",
)
CONTEXT_OVERFLOW_ERROR_MESSAGE_PATTERNS = (
    "maximum context length",
    "maximum context size",
    "prompt is too long",
    "input is too long",
    "reduce the length of the messages",
    "context overflow",
)
CONTEXT_OVERFLOW_CONTEXT_MARKERS = ("exceed", "maximum", "limit", "overflow", "too long")
CONTEXT_OVERFLOW_TOKEN_VALUE_PATTERN = re.compile(r"\b[0-9][0-9,._]*\s*[km]?\s+tokens?\b")
CONTEXT_OVERFLOW_MAXIMUM_CONTEXT_PATTERN = re.compile(r"\bmaximum\s+context\b")
HTTP_STATUS_ERROR_PATTERN = re.compile(
    r"\b(?:error|status(?:\s+code)?|http)\s+(400|401|403|404|429|5[0-9]{2})\b"
)
HTTP_SERVER_ERROR_MESSAGE_PATTERN = re.compile(r"\b(5[0-9]{2})\s+internal\s+server\s+error\b")
DOWNSTREAM_ERROR_PATTERN = re.compile(r"\bdownstream\s+error\s+(429|400|401|403|404|5[0-9]{2})\b")

DAILY_QUOTA_DAY_MARKERS = ("daily", "per-day", "today", "24h")
DAILY_QUOTA_QUOTA_MARKERS = ("allocation", "quota", "limit", "exhausted", "used up")
MONTHLY_QUOTA_MARKERS = ("monthly", "per-month", "month")
UPSTREAM_OVERLOAD_MARKERS = (
    "concurrency limit",
    "too many concurrent requests",
    "server overloaded",
)

# Wording differs per vendor ("does not support being set to required or
# object in thinking mode", "tool_choice must be one of auto, none", ...), so a
# signal only counts when it names the parameter *and* carries a rejection
# marker. Matching the parameter name alone would also catch schema complaints
# about the tools themselves, which a downgrade would not fix.
FORCED_TOOL_CHOICE_PARAM_MARKER = "tool_choice"
FORCED_TOOL_CHOICE_UNSUPPORTED_MARKERS = (
    "not support",
    "unsupported",
    "not allowed",
    "not available",
    "must be one of",
    "cannot be set",
)

# Output-token ceiling named by the upstream when it refuses a request limit.
# Only 400/422 count: that is how vendors reject a parameter, and widening the
# set would risk reading ordinary 5xx/429 bodies as a ceiling.
COMPLETION_TOKEN_CAP_STATUS_CODES = frozenset({400, 422})
# Keep in sync with _COMPLETION_LIMIT_FIELDS in model_selection_strategy.py.
COMPLETION_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
_CAP_FIELD = r"max_(?:completion_|output_)?tokens"
_CAP_NUM = r"[`'\"]?(\d[\d,]*)"
# Applied to lower-cased signals, most specific first; group 1 is the ceiling.
COMPLETION_TOKEN_CAP_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        # OpenAI: "Invalid 'max_tokens': integer above maximum value. Expected a value <= 4096"
        rf"\b{_CAP_FIELD}\b[^0-9]{{0,40}}integer above maximum value.{{0,10}}expected a value\s*(?:<=|\u2264)\s*{_CAP_NUM}",
        # Anthropic: "max_tokens: 100000 > 64000, which is the maximum allowed ..."
        rf"\b{_CAP_FIELD}\s*:\s*\d[\d,]*\s*>\s*{_CAP_NUM}",
        # OpenAI: "This model supports at most 4096 completion tokens"
        rf"\bat most {_CAP_NUM}\s+(?:completion|output) tokens",
        # Groq and generic: "`max_tokens` must be less than or equal to `8192`"
        rf"\b{_CAP_FIELD}\b[`'\"]?\s+(?:must|should|needs to)\s+be\s+"
        rf"(?:less than or equal to|at most|no more than|no greater than|not greater than|<=|\u2264)\s*{_CAP_NUM}",
        rf"\bmaximum value for [`'\"]?{_CAP_FIELD}\b[`'\"]?\s+is\s*{_CAP_NUM}",
        # DeepSeek: "the valid range of max_tokens is [1, 8192]"
        rf"\bvalid range of {_CAP_FIELD} is\s*\[\s*\d[\d,]*\s*,\s*(\d[\d,]*)\s*\]",
        # pydantic/vLLM: the field (``loc``) is followed by its own message. The
        # window must not reach another error's message or cross an object
        # boundary, or a neighbouring field's bound (temperature <= 2) is read.
        rf"{_CAP_FIELD}(?:(?!input should)[^{{}}]){{0,120}}?input should be (?:less than or equal to|<=)\s*{_CAP_NUM}",
        # "max_tokens cannot exceed 8192": the verb must follow the field itself
        # (another field's bound, e.g. "top_p must not exceed 1", is not read),
        # and a combined prompt+output bound ("prompt + max_tokens ...",
        # "... 8192 tokens in total") is not an output ceiling.
        r"(?<![\w+])(?<!and )(?<!plus )(?<!\+ )(?<!and `)(?<!and ')(?<!and \")"
        rf"[`'\"]?{_CAP_FIELD}\b[`'\"]?(?:\s+(?:value|parameter|field))?"
        rf"\s+(?:cannot|must not|should not) exceed\s*{_CAP_NUM}(?![\d,])(?!\s*(?:tokens\s+)?in total)",
    )
)

# Provider circuit breaker: only upstream-availability failures count. 429 and
# 401/403 are about a key/quota, other 4xx about the request, and behavior
# failures about the model, so none of them say the provider itself is down.
CIRCUIT_BREAKER_STATUS_CODES = frozenset({408, 500, 502, 503, 504})
CIRCUIT_BREAKER_ERROR_TYPES = frozenset({"read_timeout", "connect_timeout", "connect_error"})
# httpx exception names that classify_error() does not tell apart. PoolTimeout
# is deliberately absent: it means the gateway ran out of connections.
CIRCUIT_BREAKER_CONNECTION_ERROR_PATTERN = re.compile(
    r"^(?:remoteprotocolerror|readerror|writetimeout)\b"
)
# Text of the skip reason produced by UpstreamRoutingState for an open breaker.
CIRCUIT_SKIP_REASON_MARKER = "provider circuit breaker"

LEARNED_LIMIT_VALUE_PATTERN = re.compile(r"\blimit[:\s]+([\d,]+)", re.IGNORECASE)
# z.ai (Zhipu) 429 code 1308: "Your limit will reset at 2026-12-06 10:03:25".
# The timestamp carries no zone and is Beijing time (UTC+8).
QUOTA_RESET_AT_PATTERN = re.compile(r"limit will reset at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
QUOTA_RESET_AT_TIMEZONE = timezone(timedelta(hours=8))
# Checked in this order so a message naming multiple periods/units resolves to
# the most specific axis: "day" before "minute", "tokens" before "requests".
LEARNED_LIMIT_AXIS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tpd", re.compile(r"tokens per day|\btpd\b", re.IGNORECASE)),
    ("tpm", re.compile(r"tokens per minute|\btpm\b", re.IGNORECASE)),
    ("rpd", re.compile(r"requests per day|\brpd\b", re.IGNORECASE)),
    ("rpm", re.compile(r"requests per minute|\brpm\b", re.IGNORECASE)),
)


def classify_error(error_detail: object | None) -> str | None:
    """Classify an error detail into a standardized error_type."""
    if not error_detail:
        return None
    # Package D: a ModelBehaviorFailureDetail already carries its own
    # registered failure class (empty_completion/format_ignored/...); use it
    # verbatim so it flows into fallback events and the attempt trail as-is.
    behavior_class = getattr(error_detail, "behavior_class", None)
    if behavior_class:
        return behavior_class
    if _is_context_overflow_error(error_detail):
        return "context_overflow"

    status_code = getattr(error_detail, "status_code", None)
    if isinstance(status_code, int) and (
        status_code in {400, 401, 403, 404, 429} or 500 <= status_code <= 599
    ):
        return f"http_{status_code}"
    if CIRCUIT_SKIP_REASON_MARKER in str(error_detail).lower():
        return "circuit_open"

    lower = str(error_detail).lower()
    if "readtimeout" in lower or "read timed out" in lower:
        return "read_timeout"
    if "connecttimeout" in lower or "connect timed out" in lower:
        return "connect_timeout"
    if "connecterror" in lower or "connection refused" in lower:
        return "connect_error"
    # Check HTTP status codes
    if '"code":"429"' in lower:
        return "http_429"
    status_match = HTTP_STATUS_ERROR_PATTERN.search(lower)
    if status_match:
        return f"http_{status_match.group(1)}"
    server_error_match = HTTP_SERVER_ERROR_MESSAGE_PATTERN.search(lower)
    if server_error_match:
        return f"http_{server_error_match.group(1)}"
    # Check for "Downstream error XXX"
    downstream_error_match = DOWNSTREAM_ERROR_PATTERN.search(lower)
    if downstream_error_match:
        return f"http_{downstream_error_match.group(1)}"
    return "unknown"


def is_circuit_breaker_failure(error_detail: object | None) -> bool:
    """True when an attempt error says the provider itself is unavailable."""
    if not error_detail:
        return False
    if getattr(error_detail, "behavior_class", None):
        return False
    status_code = getattr(error_detail, "status_code", None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        # A real HTTP status wins over whatever the response body says.
        return status_code in CIRCUIT_BREAKER_STATUS_CODES
    if classify_error(error_detail) in CIRCUIT_BREAKER_ERROR_TYPES:
        return True
    return bool(CIRCUIT_BREAKER_CONNECTION_ERROR_PATTERN.match(str(error_detail).strip().lower()))


def is_daily_quota_exhausted_error(error_detail: object) -> bool:
    """True when one error signal names both a daily period and a quota exhaustion.

    Requires both markers in the *same* signal (e.g. "daily quota exhausted",
    "used up your per-day allocation") so an error that only mentions "today"
    or only mentions "limit" is not mistaken for a daily-quota reset.
    """
    for signal in _extract_error_signal_candidates(error_detail):
        has_day_marker = any(marker in signal for marker in DAILY_QUOTA_DAY_MARKERS)
        has_quota_marker = any(marker in signal for marker in DAILY_QUOTA_QUOTA_MARKERS)
        if has_day_marker and has_quota_marker:
            return True
    return False


def is_confirmed_upstream_overload_error(error_detail: object) -> bool:
    """True only for a 429/503 that explicitly identifies upstream overload."""
    if classify_error(error_detail) not in {"http_429", "http_503"}:
        return False

    signals = _extract_error_signal_candidates(error_detail)
    diagnostic_detail = getattr(error_detail, "diagnostic_detail", None)
    if isinstance(diagnostic_detail, str):
        signals.extend(_extract_error_signal_candidates(diagnostic_detail))

    for signal in signals:
        has_period_marker = any(marker in signal for marker in DAILY_QUOTA_DAY_MARKERS) or any(
            marker in signal for marker in MONTHLY_QUOTA_MARKERS
        )
        has_quota_marker = any(marker in signal for marker in DAILY_QUOTA_QUOTA_MARKERS)
        if has_period_marker and has_quota_marker:
            return False

    return any(marker in signal for signal in signals for marker in UPSTREAM_OVERLOAD_MARKERS)


def parse_quota_reset_at_from_error(error_detail: object) -> datetime | None:
    """Absolute quota reset time named in an upstream error body, if any."""
    for signal in _extract_error_signal_candidates(error_detail):
        match = QUOTA_RESET_AT_PATTERN.search(signal)
        if match:
            return datetime.fromisoformat(match.group(1)).replace(tzinfo=QUOTA_RESET_AT_TIMEZONE)
    return None


def parse_learned_limit_from_error(error_detail: object) -> tuple[str, int] | None:
    """Parse a ``limit: <value>`` hint and its axis from an upstream error body.

    Returns ``(axis, value)`` for the first signal that carries both a numeric
    limit and an unambiguous axis marker (``rpm``/``rpd``/``tpm``/``tpd``), or
    ``None`` when no signal has a determinable axis.
    """
    for signal in _extract_error_signal_candidates(error_detail):
        value_match = LEARNED_LIMIT_VALUE_PATTERN.search(signal)
        if not value_match:
            continue
        for axis, axis_pattern in LEARNED_LIMIT_AXIS_PATTERNS:
            if axis_pattern.search(signal):
                return axis, int(value_match.group(1).replace(",", ""))
    return None


def is_forced_tool_choice_unsupported_error(error_detail: object) -> bool:
    """Whether the upstream rejected the request *because* ``tool_choice`` was forced.

    Some upstreams accept ``tools`` but refuse to be told they must call one:
    alibaba's compatible-mode endpoint answers ``tool_choice`` set to
    ``required`` (or to a named-function object) with a 400 whenever the model
    runs in thinking mode, which it cannot be talked out of.
    """
    signals = _extract_error_signal_candidates(error_detail)
    diagnostic_detail = getattr(error_detail, "diagnostic_detail", None)
    if isinstance(diagnostic_detail, str) and diagnostic_detail:
        # Streaming requests carry the provider text only here.
        signals.extend(_extract_error_signal_candidates(diagnostic_detail))
    for signal in signals:
        if FORCED_TOOL_CHOICE_PARAM_MARKER not in signal:
            continue
        if any(marker in signal for marker in FORCED_TOOL_CHOICE_UNSUPPORTED_MARKERS):
            return True
    return False


def has_forced_tool_choice(payload: dict) -> bool:
    """Whether the payload demands a tool call (``"required"`` or a named function)."""
    tool_choice = payload.get("tool_choice")
    return tool_choice == "required" or isinstance(tool_choice, dict)


def downgrade_forced_tool_choice(payload: dict) -> bool:
    """Lower a forced ``tool_choice`` to ``"auto"``, returning whether it changed.

    This weakens what the caller asked for -- "you must call a tool" becomes
    "call one if you want" -- so it is only ever applied against an upstream
    that has itself rejected the forced form, and every application is logged
    and surfaced in the routing status rows.
    """
    if not has_forced_tool_choice(payload):
        return False
    payload["tool_choice"] = "auto"
    return True


# A bound on prompt + output together (or on what the context leaves), or a
# rate, is not an output ceiling.
# Looked for in the clause around a match: learning a false ceiling would
# shrink every later request, while a missed one only leaves it as it was.
_COMBINED_LIMIT_MARKERS = re.compile(
    r"\+|\s-\s|\b(?:sum|plus|minus|including|includes|combined|together|total|prompt"
    r"|remaining|available|context)\b"
    r"|\binput[_ ]tokens\b|\binputs\b|\bper\s+(?:second|minute|hour|day)\b"
)
_CLAUSE_BOUNDARY = re.compile(r"[.;](?:\s|$)|\n")


def _cap_clause(signal: str, match: re.Match[str]) -> str:
    start = max((m.end() for m in _CLAUSE_BOUNDARY.finditer(signal, 0, match.start())), default=0)
    following = _CLAUSE_BOUNDARY.search(signal, match.end())
    return signal[start:following.start() if following else len(signal)]


def parse_completion_token_cap_from_error(error_detail: object) -> int | None:
    """Extract the output-token ceiling an upstream names when it refuses a limit.

    Returns ``None`` unless the error is a 400/422 that states a positive
    maximum for the completion-limit parameter. Context-window overflows
    ("maximum context length ... requested ...") name the window, not an
    output ceiling, and are left to the context-overflow handling.
    """
    if getattr(error_detail, "status_code", None) not in COMPLETION_TOKEN_CAP_STATUS_CODES:
        return None
    diagnostic_detail = getattr(error_detail, "diagnostic_detail", None)
    if _is_context_overflow_error(error_detail):
        return None
    signals = _extract_error_signal_candidates(error_detail)
    if isinstance(diagnostic_detail, str) and diagnostic_detail:
        # Streaming requests carry the provider text only here.
        if _is_context_overflow_error(diagnostic_detail):
            return None
        signals.extend(_extract_error_signal_candidates(diagnostic_detail))
    for signal in signals:
        for pattern in COMPLETION_TOKEN_CAP_PATTERNS:
            match = pattern.search(signal)
            if match is None:
                continue
            if _COMBINED_LIMIT_MARKERS.search(_cap_clause(signal, match)):
                return None
            cap = int(match.group(1).replace(",", ""))
            if cap > 0:
                return cap
    return None


def clamp_completion_limit(payload: dict, cap: int) -> list[str]:
    """Lower every completion-limit field above ``cap`` to ``cap``.

    Returns the changed field names. Never raises a limit, never adds a
    missing field, and leaves non-numeric values alone.
    """
    changed: list[str] = []
    for field_name in COMPLETION_LIMIT_FIELDS:
        value = payload.get(field_name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value > cap:
            payload[field_name] = cap
            changed.append(field_name)
    return changed


def _format_fallback_error_summary_value(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _extract_system_message_preview(attempt_payload: dict, limit: int = 100) -> str | None:
    messages = attempt_payload.get("messages")
    if not isinstance(messages, list):
        return None

    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "system":
            continue

        content = message.get("content")
        content_parts: list[str] = []
        if isinstance(content, str):
            content_parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    content_parts.append(item)
                    continue
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        content_parts.append(text)
        elif isinstance(content, dict):
            text = content.get("text")
            if isinstance(text, str):
                content_parts.append(text)

        if not content_parts:
            return None

        normalized_preview = re.sub(r"\s+", " ", "".join(content_parts)).strip()
        if not normalized_preview:
            return None
        return normalized_preview[:limit]

    return None


def _summarize_fallback_attempt_payload(
    attempt_payload: dict | None,
    is_streaming: bool | None = None,
) -> str:
    if not isinstance(attempt_payload, dict):
        return ""

    redacted_payload = redact_payload_for_log(attempt_payload)
    summary_parts: list[str] = []

    model = redacted_payload.get("model")
    if model:
        summary_parts.append(f"model={_format_fallback_error_summary_value(model)}")

    response_format = redacted_payload.get("response_format")
    if isinstance(response_format, dict):
        response_format_type = response_format.get("type")
        if response_format_type:
            summary_parts.append(f"response_format.type={_format_fallback_error_summary_value(response_format_type)}")
            if response_format_type == "json_object":
                system_preview = _extract_system_message_preview(attempt_payload)
                if system_preview:
                    summary_parts.append(f"system_preview={json.dumps(system_preview, ensure_ascii=False)}")

    stream_value = redacted_payload.get("stream", is_streaming)
    if stream_value is not None:
        summary_parts.append(f"stream={_format_fallback_error_summary_value(stream_value)}")

    for key in ("max_tokens", "temperature"):
        if key in redacted_payload:
            summary_parts.append(f"{key}={_format_fallback_error_summary_value(redacted_payload[key])}")

    provider_config = redacted_payload.get("provider")
    if isinstance(provider_config, dict) and provider_config.get("order"):
        summary_parts.append(
            f"provider.order={_format_fallback_error_summary_value(provider_config['order'])}"
        )

    return ", ".join(summary_parts)


def _build_fallback_error_message(
    error_detail: str | None,
    attempt_payload: dict | None,
    is_streaming: bool | None = None,
) -> str | None:
    if not error_detail:
        return None

    diagnostic_detail = getattr(error_detail, "diagnostic_detail", None)
    if diagnostic_detail:
        return diagnostic_detail

    is_generic_status_code_error = re.search(
        r"\brequest failed with status code (400|401|403|404|429|500|502|503)\b",
        error_detail,
        re.IGNORECASE,
    )
    error_type = classify_error(error_detail)
    should_append_summary = bool(is_generic_status_code_error) or error_type in {
        "read_timeout",
        "connect_timeout",
        "connect_error",
    }

    if not should_append_summary:
        return error_detail

    payload_summary = _summarize_fallback_attempt_payload(attempt_payload, is_streaming=is_streaming)
    if not payload_summary:
        return error_detail

    error_message = error_detail.rstrip()
    if error_message.endswith("."):
        return f"{error_message} Request summary: {payload_summary}."
    return f"{error_message}. Request summary: {payload_summary}."


def _provider_requires_single_system_message(provider_model: str | None) -> bool:
    return isinstance(provider_model, str) and provider_model.startswith("mm.MiniMax-")


def _drop_empty_text_content_blocks(provider_payload: dict) -> None:
    """Drop ``{"type": "text", "text": ""}`` blocks that stricter providers reject.

    Clients that normalize every message into OpenAI content parts turn a
    message legitimately carrying no text (an assistant turn that is only tool
    calls) into a single empty text block; api.kimi.com answers those with
    ``400 text content is empty``. Only exactly-empty text is dropped:
    whitespace-only text is accepted upstream and stays untouched.

    A message left with no blocks keeps its original content unless it carries
    ``tool_calls`` -- then the content key is removed, which is the shape such a
    message has natively. Inventing content for an otherwise empty message would
    hide a malformed request instead of letting the provider reject it.
    """
    messages = provider_payload.get("messages")
    if not isinstance(messages, list):
        return

    new_messages: list | None = None
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue

        content = message.get("content")
        if not isinstance(content, list):
            continue

        kept_blocks = [
            block
            for block in content
            if not (
                isinstance(block, dict)
                and block.get("type") == "text"
                and block.get("text") == ""
            )
        ]
        if len(kept_blocks) == len(content):
            continue

        if kept_blocks:
            updated_message = dict(message)
            updated_message["content"] = kept_blocks
        elif message.get("tool_calls"):
            updated_message = dict(message)
            updated_message.pop("content", None)
        else:
            continue

        if new_messages is None:
            new_messages = list(messages)
        new_messages[idx] = updated_message

    if new_messages is not None:
        provider_payload["messages"] = new_messages


def _normalize_provider_attempt_payload(provider_payload: dict, provider_model: str | None = None) -> None:
    """Normalize payload bits that stricter OpenAI-compatible providers reject."""
    if provider_payload.get("response_format") is None:
        provider_payload.pop("response_format", None)

    _drop_empty_text_content_blocks(provider_payload)

    if _provider_requires_single_system_message(provider_model):
        messages = provider_payload.get("messages")
        if isinstance(messages, list):
            system_indices = [
                idx
                for idx, message in enumerate(messages)
                if isinstance(message, dict) and message.get("role") == "system"
            ]
            if len(system_indices) > 1:
                merged_system_message = copy.deepcopy(messages[system_indices[0]])
                merged_parts: list[str] = []
                for idx in system_indices:
                    content = messages[idx].get("content")
                    if content is None:
                        continue
                    if isinstance(content, str):
                        merged_parts.append(content)
                    else:
                        merged_parts.append(json.dumps(content, ensure_ascii=False))
                merged_system_message["content"] = "\n\n".join(part for part in merged_parts if part)

                provider_payload["messages"] = [
                    merged_system_message if idx == system_indices[0] else message
                    for idx, message in enumerate(messages)
                    if idx == system_indices[0] or idx not in system_indices
                ]

    tools = provider_payload.get("tools")
    if not isinstance(tools, list):
        return

    normalized_tools: list[object] = []
    changed = False
    for tool in tools:
        if (
            not isinstance(tool, dict)
            or tool.get("type") != "function"
            or not isinstance(tool.get("function"), dict)
        ):
            normalized_tools.append(tool)
            continue

        function_payload = tool["function"]
        if "parameters" in function_payload and function_payload["parameters"] is not None:
            normalized_tools.append(tool)
            continue

        normalized_tool = copy.deepcopy(tool)
        normalized_tool["function"]["parameters"] = {"type": "object", "properties": {}}
        normalized_tools.append(normalized_tool)
        changed = True

    if changed:
        provider_payload["tools"] = normalized_tools

    # Rewrite JSON Schema dialects (draft-04 vs draft-07, nullable unions,
    # unsupported meta keys) to the most broadly-compatible form.
    provider_payload["tools"] = normalize_openai_tools(provider_payload["tools"])


def _log_failed_attempt_warning(
    provider_model: str,
    provider_name: str,
    error_detail: str | None,
    target_url: str,
    attempt_payload: dict,
    *,
    sub_provider: str | None = None,
) -> None:
    payload_to_log = redact_payload_for_log(
        attempt_payload,
        include_messages=settings.log_fallback_full_messages,
    )

    if sub_provider:
        logging.warning(
            "Failed attempt with model '%s' via '%s' and subprovider '%s'.\r\nError: %s\r\nTarget Url: %s\r\nPayload: %s",
            provider_model,
            provider_name,
            sub_provider,
            error_detail,
            target_url,
            payload_to_log,
        )
    else:
        logging.warning(
            "Failed attempt with model '%s' via '%s'.\r\nError: %s\r\nTarget Url: %s\r\nPayload: %s",
            provider_model,
            provider_name,
            error_detail,
            target_url,
            payload_to_log,
        )

    if not settings.log_fallback_full_messages:
        return

    messages = attempt_payload.get("messages")
    if messages is None:
        if sub_provider:
            logging.warning(
                "Failed attempt payload for model '%s' via '%s' and subprovider '%s' has no 'messages' key. Payload keys: %s",
                provider_model,
                provider_name,
                sub_provider,
                sorted(attempt_payload.keys()),
            )
        else:
            logging.warning(
                "Failed attempt payload for model '%s' via '%s' has no 'messages' key. Payload keys: %s",
                provider_model,
                provider_name,
                sorted(attempt_payload.keys()),
            )
        return

    if sub_provider:
        logging.warning(
            "Failed attempt raw messages for model '%s' via '%s' and subprovider '%s': %s",
            provider_model,
            provider_name,
            sub_provider,
            messages,
        )
    else:
        logging.warning(
            "Failed attempt raw messages for model '%s' via '%s': %s",
            provider_model,
            provider_name,
            messages,
        )


def _collect_error_signal_strings(value: object, signals: list[str]) -> None:
    if isinstance(value, str):
        stripped_value = value.strip()
        if stripped_value:
            signals.append(stripped_value)
        return

    if isinstance(value, dict):
        for key in ("error", "detail", "message", "code", "type"):
            if key in value:
                _collect_error_signal_strings(value[key], signals)
        for nested_value in value.values():
            if isinstance(nested_value, dict | list):
                _collect_error_signal_strings(nested_value, signals)
        return

    if isinstance(value, list):
        for item in value:
            _collect_error_signal_strings(item, signals)


def _extract_error_signal_candidates(error_detail: object) -> list[str]:
    raw_signals: list[str] = []
    _collect_error_signal_strings(error_detail, raw_signals)

    if isinstance(error_detail, str):
        try:
            parsed_error = sanitize_payload(json.loads(error_detail))
        except Exception:
            parsed_error = None
        if parsed_error is not None:
            _collect_error_signal_strings(parsed_error, raw_signals)

    unique_signals: list[str] = []
    seen_signals: set[str] = set()
    for signal in raw_signals:
        normalized_signal = signal.lower()
        if normalized_signal in seen_signals:
            continue
        seen_signals.add(normalized_signal)
        unique_signals.append(normalized_signal)

    return unique_signals


def _has_requested_token_overflow_signal(signal: str) -> bool:
    if "requested" not in signal or "tokens" not in signal:
        return False
    if any(marker in signal for marker in CONTEXT_OVERFLOW_CONTEXT_MARKERS):
        return True
    return bool(CONTEXT_OVERFLOW_TOKEN_VALUE_PATTERN.search(signal))


def _is_context_overflow_error(error_detail: object) -> bool:
    for signal in _extract_error_signal_candidates(error_detail):
        if any(code_pattern in signal for code_pattern in CONTEXT_OVERFLOW_ERROR_CODE_PATTERNS):
            return True

        if any(message_pattern in signal for message_pattern in CONTEXT_OVERFLOW_ERROR_MESSAGE_PATTERNS):
            return True

        if "context window" in signal and any(marker in signal for marker in CONTEXT_OVERFLOW_CONTEXT_MARKERS):
            return True

        if "context length" in signal and any(marker in signal for marker in CONTEXT_OVERFLOW_CONTEXT_MARKERS):
            return True

        if (
            CONTEXT_OVERFLOW_MAXIMUM_CONTEXT_PATTERN.search(signal)
            and CONTEXT_OVERFLOW_TOKEN_VALUE_PATTERN.search(signal)
        ):
            return True

        if _has_requested_token_overflow_signal(signal):
            return True

        if "too many tokens" in signal and any(word in signal for word in ("prompt", "input", "context")):
            return True

    return False
