"""Detect degenerate ("bad success") non-streaming chat completions.

Some providers answer with HTTP 200 and a syntactically valid body that is
nevertheless useless: an empty assistant message with no tool call, or a
JSON-mode request whose response never contains parseable JSON. Package D
treats these as attempt failures (skipBench: the *model's* behavior, not the
upstream key, is at fault) so the fallback chain moves on instead of handing
the client a hollow 200. Only non-streaming responses are inspected here; the
streaming path is untouched.

Modeled after ``sanitizers.py``: pure functions over plain dicts, no
request/DB/FastAPI state.
"""
from __future__ import annotations

import functools
import json
import logging
import unicodedata

from ..utils.usage_tracking import estimate_token_count
from .sanitizers import (
    expects_json_object_response,
    extract_sanitized_json_object_content,
)

logger = logging.getLogger(__name__)

# Head/tail budget (in characters, each side) for the response-body preview
# logged alongside a detected failure. The failure class alone cannot tell
# "model wrote prose instead of JSON" (visible in the head) from "output was
# cut off mid-JSON by max_tokens" (visible in the tail), and dumping a full
# completion on every failed attempt would bloat the log.
DEGENERATE_PREVIEW_CHARS = 400

# Single registry of model-behavior failure classes. ``unparsed_tool_call_dialect``
# is a placeholder for the upcoming tool-call-rescue package (Package E) and is
# not produced anywhere yet.
MODEL_BEHAVIOR_FAILURE_CLASSES: frozenset[str] = frozenset(
    {
        "empty_completion",
        "format_ignored",
        "unparsed_tool_call_dialect",
        "upstream_provider_error",
        "leading_ideograph",
        "mixed_script_word",
        "stream_probe_overflow",
        "schema_mismatch",
    }
)

UPSTREAM_PROVIDER_ERROR_PREFIX = "[Error] The upstream provider"
UPSTREAM_PROVIDER_ERROR_COMPLETION_TOKENS = 14
_TOKEN_LIMIT_STOP_REASONS: frozenset[str] = frozenset({"length", "max_tokens"})


class ModelBehaviorFailureDetail(str):
    """``str`` subclass carrying the detected model-behavior failure class.

    Modeled after ``RequestErrorDetail`` (services/request_handler.py):
    wrapped as ``str`` so existing call sites (logging, comparisons, error
    classification) keep working without changes. ``behavior_class`` is
    validated against :data:`MODEL_BEHAVIOR_FAILURE_CLASSES` at construction
    time so callers cannot silently introduce an unregistered class.
    """

    behavior_class: str

    def __new__(cls, message: str, *, behavior_class: str) -> "ModelBehaviorFailureDetail":
        if behavior_class not in MODEL_BEHAVIOR_FAILURE_CLASSES:
            raise ValueError(f"Unknown model behavior failure class: {behavior_class!r}")
        instance = super().__new__(cls, message)
        instance.behavior_class = behavior_class
        return instance


def _extract_openai_message_text(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        return "".join(text_parts)
    return ""


def _detect_degenerate_openai_completion(
    response_data: dict,
    request_body_json: dict,
) -> ModelBehaviorFailureDetail | None:
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ModelBehaviorFailureDetail(
            "Model response has no 'choices'.",
            behavior_class="empty_completion",
        )

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return ModelBehaviorFailureDetail(
            "Model response has a malformed first choice.",
            behavior_class="empty_completion",
        )

    message = first_choice.get("message")
    if not isinstance(message, dict):
        return ModelBehaviorFailureDetail(
            "Model response has no 'message' in the first choice.",
            behavior_class="empty_completion",
        )

    # A legitimate refusal is not a gateway/model failure.
    if message.get("refusal"):
        return None

    tool_calls = message.get("tool_calls")
    has_tool_calls = isinstance(tool_calls, list) and bool(tool_calls)
    function_call = message.get("function_call")
    has_function_call = isinstance(function_call, dict) and bool(function_call)
    finish_reason = first_choice.get("finish_reason")
    # Diagnosing/repairing unparsed tool-call dialects is Package E's job.
    if has_tool_calls or has_function_call or finish_reason == "tool_calls":
        return None

    text_content = _extract_openai_message_text(message.get("content")).strip()
    if not text_content:
        # Thinking-model responses split the answer into "reasoning_content"
        # (chain-of-thought) and "content" (the actual answer); the rest of
        # the codebase already treats reasoning_content as real response
        # content (request_handler.py::_stream_chunk_has_response_content,
        # chat/dialects.py::_openai_response_to_responses). A non-empty
        # reasoning_content therefore isn't itself a degenerate response,
        # unless output ended because its token budget was exhausted. It also
        # must not mask a JSON-mode request that got no JSON: the client only
        # ever sees `content`, never the reasoning trace.
        reasoning_content = message.get("reasoning_content")
        has_reasoning = isinstance(reasoning_content, str) and bool(reasoning_content.strip())
        if (
            has_reasoning
            and finish_reason not in _TOKEN_LIMIT_STOP_REASONS
            and not expects_json_object_response(request_body_json)
        ):
            return None
        return ModelBehaviorFailureDetail(
            "Model returned an empty completion with no tool call.",
            behavior_class="empty_completion",
        )

    if expects_json_object_response(request_body_json) and extract_sanitized_json_object_content(text_content) is None:
        if finish_reason in _TOKEN_LIMIT_STOP_REASONS:
            return ModelBehaviorFailureDetail(
                "Model JSON response was truncated at max_tokens limit (incomplete JSON).",
                behavior_class="format_ignored",
            )
        return ModelBehaviorFailureDetail(
            "Model ignored the requested JSON response_format.",
            behavior_class="format_ignored",
        )

    return None


def _extract_anthropic_block_text(content_blocks: list, block_type: str, text_key: str) -> str:
    text_parts = [
        block.get(text_key, "")
        for block in content_blocks
        if isinstance(block, dict) and block.get("type") == block_type
    ]
    return "".join(part for part in text_parts if isinstance(part, str))


# Stored on the fallback event and printed as the failed-attempt Error line.
LEADING_IDEOGRAPH_FAILURE_MESSAGE = (
    "Fallback triggered by provider setting switch_on_leading_ideograph: "
    "the first response chunk contains an ideograph."
)
# Same provider switch for a finished reply and for a stream whose first
# chunk already contains the word. A later stream chunk cannot switch, so
# that path uses its own sentence.
MIXED_SCRIPT_WORD_FAILURE_MESSAGE = (
    "Fallback triggered by provider setting switch_on_leading_ideograph: "
    "a single word mixes letters from different alphabets."
)
MIXED_SCRIPT_STREAM_FAILURE_MESSAGE = (
    "Request failed by provider setting switch_on_leading_ideograph: "
    "a single word mixes letters from different alphabets."
)

# Letters only. A character inside one of these blocks still has to be a
# Unicode letter; punctuation in the same block just ends the word.
_ALPHABET_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    (
        "latin",
        (
            (0x0041, 0x005A),
            (0x0061, 0x007A),
            (0x00C0, 0x00D6),
            (0x00D8, 0x00F6),
            (0x00F8, 0x024F),
            (0x1E00, 0x1EFF),
            (0x2C60, 0x2C7F),
            (0xA720, 0xA7FF),
            (0xAB30, 0xAB6F),
        ),
    ),
    (
        "cyrillic",
        (
            (0x0400, 0x052F),
            (0x1C80, 0x1C8F),
            (0x2DE0, 0x2DFF),
            (0xA640, 0xA69F),
        ),
    ),
    ("greek", ((0x0370, 0x03FF), (0x1F00, 0x1FFF))),
    ("armenian", ((0x0530, 0x058F),)),
    ("hebrew", ((0x0590, 0x05FF),)),
    (
        "arabic",
        (
            (0x0600, 0x06FF),
            (0x0750, 0x077F),
            (0x08A0, 0x08FF),
            (0xFB50, 0xFDFF),
            (0xFE70, 0xFEFF),
        ),
    ),
    (
        "georgian",
        (
            (0x10A0, 0x10FF),
            (0x1C90, 0x1CBF),
            (0x2D00, 0x2D2F),
        ),
    ),
)


def _is_cjk_ideograph(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2EBEF
    )


def text_contains_ideograph(text: str) -> bool:
    """True when any character is a CJK ideograph. Hiragana, katakana, and hangul are not."""
    return any(_is_cjk_ideograph(char) for char in text)


@functools.lru_cache(maxsize=1024)
def _classify_non_ascii_char(char: str) -> tuple[bool, str | None]:
    category = unicodedata.category(char)
    if category.startswith("M") or category == "Cf":
        return True, None
    if not category.startswith("L"):
        return False, None
    code = ord(char)
    for name, ranges in _ALPHABET_RANGES:
        for start, end in ranges:
            if start <= code <= end:
                return False, name
    return False, None


def _alphabet_script(char: str) -> str | None:
    code = ord(char)
    if code < 128:
        if (65 <= code <= 90) or (97 <= code <= 122):
            return "latin"
        return None
    _, script = _classify_non_ascii_char(char)
    return script


class MixedScriptWordScanner:
    """True once one run of letters uses two alphabets.

    Digits and punctuation end the run. Combining marks and invisible
    format characters stay inside the current run and add no alphabet.
    """

    def __init__(self) -> None:
        self._scripts: set[str] = set()

    def feed(self, text: str) -> bool:
        for char in text:
            code = ord(char)
            if code < 128:
                if (65 <= code <= 90) or (97 <= code <= 122):
                    self._scripts.add("latin")
                    if len(self._scripts) > 1:
                        return True
                else:
                    self._scripts.clear()
                continue
            is_transparent, script = _classify_non_ascii_char(char)
            if is_transparent:
                continue
            if script is None:
                self._scripts.clear()
                continue
            self._scripts.add(script)
            if len(self._scripts) > 1:
                return True
        return False


def text_contains_mixed_script_word(text: str) -> bool:
    """True when one word mixes alphabets, as in ``добромcompanyстве``."""
    return MixedScriptWordScanner().feed(text)


def detect_leading_ideograph_non_stream(
    response_data: object,
    *,
    is_anthropic_provider: bool,
) -> ModelBehaviorFailureDetail | None:
    """Fail a finished chat reply that contains an ideograph or a mixed word.

    A non-streaming body arrives as one chunk, so the whole visible assistant
    text is checked. Hidden reasoning text is not that answer. An ideograph
    keeps its own message. A word with two alphabets is the same kind of
    attempt failure, with its own message.
    """
    if not isinstance(response_data, dict):
        return None
    if is_anthropic_provider:
        content_blocks = response_data.get("content")
        content_blocks = content_blocks if isinstance(content_blocks, list) else []
        text_content = _extract_anthropic_block_text(content_blocks, "text", "text")
    else:
        choices = response_data.get("choices")
        first_choice = choices[0] if isinstance(choices, list) and choices else None
        first_choice = first_choice if isinstance(first_choice, dict) else {}
        message = first_choice.get("message")
        message = message if isinstance(message, dict) else {}
        text_content = _extract_openai_message_text(message.get("content"))
    if text_contains_ideograph(text_content):
        return ModelBehaviorFailureDetail(
            LEADING_IDEOGRAPH_FAILURE_MESSAGE,
            behavior_class="leading_ideograph",
        )
    if text_contains_mixed_script_word(text_content):
        return ModelBehaviorFailureDetail(
            MIXED_SCRIPT_WORD_FAILURE_MESSAGE,
            behavior_class="mixed_script_word",
        )
    return None


def detect_upstream_provider_error_text(
    text: str,
    completion_tokens: object,
) -> ModelBehaviorFailureDetail | None:
    if (
        text.startswith(UPSTREAM_PROVIDER_ERROR_PREFIX)
        and not isinstance(completion_tokens, bool)
        and completion_tokens == UPSTREAM_PROVIDER_ERROR_COMPLETION_TOKENS
    ):
        return ModelBehaviorFailureDetail(
            "Model returned an upstream-provider error as completion text.",
            behavior_class="upstream_provider_error",
        )
    return None


def detect_upstream_provider_error_non_stream(
    response_data: object,
    provider_model: str,
    *,
    is_anthropic_provider: bool,
) -> ModelBehaviorFailureDetail | None:
    if not isinstance(response_data, dict):
        return None

    usage = response_data.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    if is_anthropic_provider:
        content_blocks = response_data.get("content")
        content_blocks = content_blocks if isinstance(content_blocks, list) else []
        text_content = _extract_anthropic_block_text(content_blocks, "text", "text")
        completion_tokens = usage.get("output_tokens")
    else:
        choices = response_data.get("choices")
        first_choice = choices[0] if isinstance(choices, list) and choices else None
        first_choice = first_choice if isinstance(first_choice, dict) else {}
        message = first_choice.get("message")
        message = message if isinstance(message, dict) else {}
        text_content = _extract_openai_message_text(message.get("content"))
        completion_tokens = usage.get("completion_tokens")

    if not text_content.startswith(UPSTREAM_PROVIDER_ERROR_PREFIX):
        return None
    if isinstance(completion_tokens, bool) or not isinstance(completion_tokens, (int, float)):
        completion_tokens = estimate_token_count(text_content, provider_model)
    return detect_upstream_provider_error_text(text_content, completion_tokens)


def _detect_degenerate_anthropic_completion(
    response_data: dict,
    request_body_json: dict,
) -> ModelBehaviorFailureDetail | None:
    content_blocks = response_data.get("content")
    if not isinstance(content_blocks, list):
        return ModelBehaviorFailureDetail(
            "Model response has no 'content' blocks.",
            behavior_class="empty_completion",
        )

    stop_reason = response_data.get("stop_reason")
    has_tool_use = any(
        isinstance(block, dict) and block.get("type") == "tool_use" for block in content_blocks
    )
    if has_tool_use or stop_reason == "tool_use":
        return None

    text_content = _extract_anthropic_block_text(content_blocks, "text", "text").strip()
    if not text_content:
        # Mirrors the OpenAI-shape reasoning_content exception: extended
        # thinking blocks (type=="thinking") are real model output, unless
        # output ended because its token budget was exhausted. The client only
        # ever sees text blocks, so thinking must not mask a JSON-mode request
        # that produced no JSON text.
        has_thinking = bool(
            _extract_anthropic_block_text(content_blocks, "thinking", "thinking").strip()
        )
        if (
            has_thinking
            and stop_reason not in _TOKEN_LIMIT_STOP_REASONS
            and not expects_json_object_response(request_body_json)
        ):
            return None
        return ModelBehaviorFailureDetail(
            "Model returned an empty completion with no tool_use block.",
            behavior_class="empty_completion",
        )

    if expects_json_object_response(request_body_json) and extract_sanitized_json_object_content(text_content) is None:
        if stop_reason in _TOKEN_LIMIT_STOP_REASONS:
            return ModelBehaviorFailureDetail(
                "Model JSON response was truncated at max_tokens limit (incomplete JSON).",
                behavior_class="format_ignored",
            )
        return ModelBehaviorFailureDetail(
            "Model ignored the requested JSON response_format.",
            behavior_class="format_ignored",
        )

    return None


def _format_text_preview(text: str, preview_chars: int | None) -> str:
    if preview_chars is None or len(text) <= preview_chars * 2:
        return json.dumps(text, ensure_ascii=False)

    head = json.dumps(text[:preview_chars], ensure_ascii=False)
    tail = json.dumps(text[-preview_chars:], ensure_ascii=False)
    omitted = len(text) - preview_chars * 2
    return f"{head} ...[{omitted} chars omitted]... {tail}"


def describe_degenerate_response(
    response_data: object,
    *,
    is_anthropic_provider: bool,
    include_full_text: bool = False,
) -> str:
    """Summarize a degenerate response body for the failure log line.

    The failure class says *that* the response was unusable, not *why*. This
    adds the stop reason, the completion-token count and a head/tail preview
    of the text the model actually produced, which is what separates "wrote
    prose instead of JSON" from "got truncated mid-JSON by max_tokens".
    ``include_full_text`` (driven by ``LOG_FALLBACK_FULL_MESSAGES``) drops the
    preview truncation, matching how the rest of the fallback logging gates
    full message bodies.
    """
    if not isinstance(response_data, dict):
        return "body=<non-dict>"

    preview_chars = None if include_full_text else DEGENERATE_PREVIEW_CHARS
    usage = response_data.get("usage")
    usage = usage if isinstance(usage, dict) else {}

    if is_anthropic_provider:
        content_blocks = response_data.get("content")
        content_blocks = content_blocks if isinstance(content_blocks, list) else []
        text_content = _extract_anthropic_block_text(content_blocks, "text", "text")
        reasoning_content = _extract_anthropic_block_text(content_blocks, "thinking", "thinking")
        stop_reason = response_data.get("stop_reason")
        completion_tokens = usage.get("output_tokens")
    else:
        choices = response_data.get("choices")
        first_choice = choices[0] if isinstance(choices, list) and choices else None
        first_choice = first_choice if isinstance(first_choice, dict) else {}
        message = first_choice.get("message")
        message = message if isinstance(message, dict) else {}
        text_content = _extract_openai_message_text(message.get("content"))
        raw_reasoning = message.get("reasoning_content")
        reasoning_content = raw_reasoning if isinstance(raw_reasoning, str) else ""
        stop_reason = first_choice.get("finish_reason")
        completion_tokens = usage.get("completion_tokens")

    return (
        f"stop_reason={stop_reason!r}, "
        f"completion_tokens={completion_tokens!r}, "
        f"content_chars={len(text_content)}, "
        f"reasoning_chars={len(reasoning_content)}, "
        f"content={_format_text_preview(text_content, preview_chars)}"
    )


def detect_degenerate_non_stream_response(
    response_data: object,
    request_body_json: dict,
    *,
    is_anthropic_provider: bool,
) -> ModelBehaviorFailureDetail | None:
    """Detect a degenerate HTTP-200 non-streaming chat completion.

    Only inspects the first choice / response (``n > 1`` is out of scope: a
    client requesting multiple completions still only needs one usable
    result to avoid failover). Returns ``None`` when the response is not
    recognizably a dict in the expected shape, since malformed non-dict
    bodies are already handled upstream by ``make_llm_request``.
    """
    if not isinstance(response_data, dict):
        return None
    if is_anthropic_provider:
        return _detect_degenerate_anthropic_completion(response_data, request_body_json)
    return _detect_degenerate_openai_completion(response_data, request_body_json)
