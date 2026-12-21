from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
from urllib.parse import urlsplit


# Package D deliberately widens this from {"json_object"} to also cover
# "json_schema": both response_format types promise the client a parseable
# JSON payload, and Package D's degenerate-response detector (format_ignored)
# needs to recognize a json_schema request whose model ignored the format just
# as much as a json_object one. This is a conscious blast-radius expansion of
# the existing cosmetic sanitizer in expects_json_object_response() (it now
# also runs non-stream/stream JSON-object sanitization for json_schema
# requests), not just the new detector.
JSON_OBJECT_RESPONSE_FORMAT_TYPES = frozenset({"json_object", "json_schema"})
JSON_MARKDOWN_CODE_BLOCK_RE = re.compile(
    r"^\s*```(?:json)?\s*(?P<payload>.*?)\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)
JSON_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)


def response_format_type(request_body_json: dict) -> str | None:
    response_format = request_body_json.get("response_format")
    if not isinstance(response_format, dict):
        return None

    response_type = response_format.get("type")
    return response_type if isinstance(response_type, str) else None


def expects_json_object_response(request_body_json: dict) -> bool:
    return response_format_type(request_body_json) in JSON_OBJECT_RESPONSE_FORMAT_TYPES


def is_json_object_payload(text: str) -> bool:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False

    return isinstance(parsed, dict)


def strip_think_blocks(text: str) -> str:
    return JSON_THINK_BLOCK_RE.sub("", text)


def unwrap_json_object_markdown_wrapper(text: str) -> str | None:
    stripped_text = text.strip()
    candidates: list[str] = []

    markdown_match = JSON_MARKDOWN_CODE_BLOCK_RE.fullmatch(stripped_text)
    if markdown_match:
        payload = markdown_match.group("payload").strip()
        if payload:
            candidates.append(payload)

    if stripped_text.lower().startswith("json"):
        prefixed_payload = stripped_text[4:].lstrip(" \t\r\n:")
        if prefixed_payload:
            candidates.append(prefixed_payload)

    for candidate in candidates:
        if is_json_object_payload(candidate):
            return candidate

    return None


def _bracketed_json_slices(text: str) -> list[str]:
    """Port of ``candidateJsonSlices`` (freellmapi): brace/bracket-bounded slices.

    Returns the substring from the first ``{`` to the last ``}`` and the
    substring from the first ``[`` to the last ``]`` (whichever are present),
    longest first, so a caller trying each in turn favors the more complete
    candidate before a shorter one.
    """
    slices: list[str] = []

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and first_brace < last_brace:
        slices.append(text[first_brace : last_brace + 1])

    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and first_bracket < last_bracket:
        slices.append(text[first_bracket : last_bracket + 1])

    slices.sort(key=len, reverse=True)
    return slices


def extract_sanitized_json_object_content(text: str) -> str | None:
    stripped_text = text.strip()
    candidates = [stripped_text]

    without_think_blocks = strip_think_blocks(stripped_text).strip()
    if without_think_blocks != stripped_text:
        candidates.append(without_think_blocks)

    for candidate in candidates:
        if is_json_object_payload(candidate):
            return candidate

        unwrapped_candidate = unwrap_json_object_markdown_wrapper(candidate)
        if unwrapped_candidate is not None:
            return unwrapped_candidate

    # Last-resort candidate: a prose-wrapped JSON object recovered by slicing
    # from the first "{" to the last "}" (or "[" .. "]"), longest match first.
    for candidate in candidates:
        for bracket_slice in _bracketed_json_slices(candidate):
            if is_json_object_payload(bracket_slice):
                return bracket_slice

    return None


def sanitize_json_object_response_content(response_data: dict, requested_model: str) -> None:
    choices = response_data.get("choices")
    if not isinstance(choices, list):
        return

    for choice in choices:
        if not isinstance(choice, dict):
            continue

        message = choice.get("message")
        if not isinstance(message, dict):
            continue

        content = message.get("content")
        if not isinstance(content, str):
            continue

        sanitized_content = extract_sanitized_json_object_content(content)
        if sanitized_content is None:
            continue

        if sanitized_content != content:
            logging.info("Sanitized non-stream JSON response content for model '%s'.", requested_model)
            message["content"] = sanitized_content


def sanitize_openai_response_content_think_tags(response_data: dict, requested_model: str) -> None:
    choices = response_data.get("choices")
    if not isinstance(choices, list):
        return

    for choice in choices:
        if not isinstance(choice, dict):
            continue

        message = choice.get("message")
        if not isinstance(message, dict):
            continue

        content = message.get("content")
        if not isinstance(content, str):
            continue

        sanitized_content = strip_think_blocks(content)
        if sanitized_content == content:
            continue

        logging.info("Stripped <think> tags from non-stream response content for model '%s'.", requested_model)
        message["content"] = sanitized_content


PUA_CITATION_START = "\ue200"
PUA_CITATION_END = "\ue201"
PUA_CITATION_BLOCK_RE = re.compile(r"\ue200[^\ue201]*\ue201")
PUA_CITATION_UNCLOSED_TAIL_RE = re.compile(
    r"\ue200(?:cite|entity|navlist|filecite|image|product)[\ue202-\ue20fA-Za-z0-9_.:-]*$"
)
PUA_CITATION_CHAR_RE = re.compile(r"[\ue200-\ue20f]")
BARE_OPENAI_CITATION_RE = re.compile(
    r"(?<![A-Za-z0-9_])cite(?:turn\d+(?:search|view|news|finance|weather|sports|file|image|video|map|browse|fetch|open|click)\d+)+(?![A-Za-z0-9_])"
)
_JSON_PUA_ESCAPE_RE = re.compile(r"\\u[eE]20[0-9a-fA-F]")
_JSON_PUA_START_RE = re.compile(r"(?:\ue200|\\u[eE]200)")
_JSON_PUA_END_RE = re.compile(r"(?:\ue201|\\u[eE]201)")
_JSON_PUA_ANY_RE = re.compile(r"(?:[\ue200-\ue20f]|\\u[eE]20[0-9a-fA-F])")
_JSON_PUA_UNCLOSED_CITATION_RE = re.compile(
    r"^(?:\ue200|\\u[eE]200)(?:cite|entity|navlist|filecite|image|product)(?:[\ue202-\ue20fA-Za-z0-9_.:-]|\\u[eE]20[2-9a-fA-F])*$"
)
PUA_STREAM_BUFFER_MAX_CHARS = 4096
_STREAM_EMITTED_TEXT_MAX_CHARS = 524288
_ALLOWED_CITATION_SCHEMES = frozenset({"http", "https"})


@dataclass(frozen=True)
class UrlCitation:
    url: str
    title: str | None = None
    start_index: int | None = None
    end_index: int | None = None


def _normalize_citation_url(raw_url: object) -> str | None:
    if not isinstance(raw_url, str):
        return None
    url = raw_url.strip()
    if not url:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if parsed.scheme.lower() not in _ALLOWED_CITATION_SCHEMES or not parsed.netloc:
        return None
    return url


def _normalize_citation_index(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _normalize_citation_title(raw_title: object) -> str | None:
    if not isinstance(raw_title, str):
        return None
    collapsed = " ".join(raw_title.split())
    return collapsed or None


def extract_url_citations(annotations: object) -> list[UrlCitation]:
    """Extract valid HTTP(S) ``url_citation`` entries from Responses or Chat Completions annotations."""
    if not isinstance(annotations, list):
        return []

    citations: list[UrlCitation] = []
    for item in annotations:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "url_citation":
            nested = item.get("url_citation")
            source = nested if isinstance(nested, dict) else item
        elif isinstance(item.get("url_citation"), dict):
            source = item["url_citation"]
        else:
            continue

        url = _normalize_citation_url(source.get("url"))
        if url is None:
            continue
        citations.append(
            UrlCitation(
                url=url,
                title=_normalize_citation_title(source.get("title")),
                start_index=_normalize_citation_index(source.get("start_index")),
                end_index=_normalize_citation_index(source.get("end_index")),
            )
        )
    return citations


def extract_top_level_citations(citations_field: object) -> list[UrlCitation]:
    """Extract valid HTTP(S) citations from top-level ``citations`` lists (strings or dicts)."""
    if not isinstance(citations_field, list):
        return []

    citations: list[UrlCitation] = []
    for item in citations_field:
        if isinstance(item, str):
            url = _normalize_citation_url(item)
            if url is not None:
                citations.append(UrlCitation(url=url))
            continue
        if not isinstance(item, dict):
            continue
        nested = item.get("url_citation")
        source = nested if isinstance(nested, dict) else item
        url = _normalize_citation_url(source.get("url"))
        if url is None:
            continue
        citations.append(
            UrlCitation(
                url=url,
                title=_normalize_citation_title(source.get("title")),
                start_index=_normalize_citation_index(source.get("start_index")),
                end_index=_normalize_citation_index(source.get("end_index")),
            )
        )
    return citations


def format_markdown_citation(citation: UrlCitation) -> str:
    """Format a ``UrlCitation`` as a Markdown link ``[label](url)``."""
    label = citation.title
    if not label:
        try:
            parsed = urlsplit(citation.url)
            label = parsed.hostname or parsed.netloc or citation.url
        except ValueError:
            label = citation.url
    escaped_label = label.replace("]", r"\]")
    safe_url = citation.url.replace(" ", "%20").replace(")", "%29")
    return f"[{escaped_label}]({safe_url})"


def strip_pua_citation_markers(text: str) -> str:
    """Strip OpenAI Private Use Area citation blocks, stray PUA chars, and bare citation tokens."""
    if not text:
        return text
    cleaned = text
    if PUA_CITATION_CHAR_RE.search(cleaned):
        cleaned = PUA_CITATION_BLOCK_RE.sub("", cleaned)
        if PUA_CITATION_START in cleaned:
            cleaned = PUA_CITATION_UNCLOSED_TAIL_RE.sub("", cleaned)
        cleaned = PUA_CITATION_CHAR_RE.sub("", cleaned)
    if "citeturn" in cleaned:
        cleaned = BARE_OPENAI_CITATION_RE.sub("", cleaned)
    return cleaned


def _sanitize_json_value_citations(value: object) -> tuple[object, bool]:
    if isinstance(value, str):
        cleaned = strip_pua_citation_markers(value)
        return cleaned, cleaned != value
    if isinstance(value, list):
        changed = False
        out_list = []
        for item in value:
            cleaned_item, item_changed = _sanitize_json_value_citations(item)
            if item_changed:
                changed = True
            out_list.append(cleaned_item)
        return (out_list, True) if changed else (value, False)
    if isinstance(value, dict):
        changed = False
        out_dict = {}
        for key, item in value.items():
            cleaned_item, item_changed = _sanitize_json_value_citations(item)
            if item_changed:
                changed = True
            out_dict[key] = cleaned_item
        return (out_dict, True) if changed else (value, False)
    return value, False


def sanitize_tool_call_arguments(arguments: str) -> str:
    """Strip PUA and bare OpenAI citation markers from JSON-encoded tool call arguments."""
    if not arguments:
        return arguments
    if (
        not PUA_CITATION_CHAR_RE.search(arguments)
        and not _JSON_PUA_ESCAPE_RE.search(arguments)
        and "citeturn" not in arguments
    ):
        return arguments
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return arguments
    sanitized, changed = _sanitize_json_value_citations(parsed)
    if not changed:
        return arguments
    return json.dumps(sanitized, ensure_ascii=False)


def _dedupe_citations_by_url(citations: list[UrlCitation]) -> list[UrlCitation]:
    by_url: dict[str, UrlCitation] = {}
    order: list[str] = []
    for citation in citations:
        existing = by_url.get(citation.url)
        if existing is None:
            by_url[citation.url] = citation
            order.append(citation.url)
        elif existing.title is None and citation.title is not None:
            by_url[citation.url] = citation
    return [by_url[url] for url in order]


def _format_sources_suffix(citations: list[UrlCitation], base_text: str) -> str:
    unique = _dedupe_citations_by_url(citations)
    remaining = [citation for citation in unique if citation.url not in base_text]
    if not remaining:
        return ""
    lines = "\n".join(f"- {format_markdown_citation(citation)}" for citation in remaining)
    prefix = "\n\nSources:\n" if base_text.strip() else "Sources:\n"
    return f"{prefix}{lines}"


def resolve_text_citations(
    text: str,
    annotations: object = None,
    *,
    extra_citations: object = None,
) -> str:
    """Resolve ``url_citation`` annotations into Markdown links and strip leftover PUA markers."""
    if not text:
        return text

    parsed_annotations = extract_url_citations(annotations)
    parsed_extra = extract_top_level_citations(extra_citations)
    if (
        not parsed_annotations
        and not parsed_extra
        and not PUA_CITATION_CHAR_RE.search(text)
        and "citeturn" not in text
    ):
        return text

    text_len = len(text)
    span_groups: dict[tuple[int, int], list[UrlCitation]] = {}
    unplaced_citations: list[UrlCitation] = []

    for citation in parsed_annotations:
        start = citation.start_index
        end = citation.end_index
        if start is not None and end is not None and 0 <= start <= end <= text_len:
            span_groups.setdefault((start, end), []).append(citation)
        else:
            unplaced_citations.append(citation)

    unplaced_citations.extend(parsed_extra)

    # Select non-overlapping spans in forward order and deduplicate adjacent identical URLs.
    accepted_replacements: list[tuple[int, int, str]] = []
    cursor = 0
    prev_end: int | None = None
    prev_urls: set[str] = set()

    for (start, end) in sorted(span_groups.keys(), key=lambda pair: (pair[0], -pair[1])):
        group = _dedupe_citations_by_url(span_groups[(start, end)])
        if start < cursor:
            unplaced_citations.extend(group)
            continue

        adjacent_to_prev = prev_end is not None and not text[prev_end:start].strip()
        if adjacent_to_prev:
            filtered_group = [c for c in group if c.url not in prev_urls]
        else:
            filtered_group = group

        if filtered_group:
            replacement = " ".join(format_markdown_citation(c) for c in filtered_group)
            accepted_replacements.append((start, end, replacement))
            prev_urls = {c.url for c in filtered_group}
        else:
            # All URLs in this span duplicated the immediately preceding adjacent span.
            # Strip the span if it is a PUA marker block so raw tokens never remain.
            if PUA_CITATION_CHAR_RE.search(text[start:end]):
                accepted_replacements.append((start, end, ""))
        cursor = end
        prev_end = end

    # Apply span replacements in reverse offset order so earlier indices stay valid.
    result = text
    for start, end, replacement in reversed(accepted_replacements):
        result = result[:start] + replacement + result[end:]

    result = strip_pua_citation_markers(result)
    if unplaced_citations:
        result += _format_sources_suffix(unplaced_citations, result)
    return result


_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_]")
_JSON_HEX4_RE = re.compile(r"[0-9a-fA-F]{4}")
_JSON_STRING_SPECIAL_RE = re.compile(r'["\\]')
_BARE_CITATION_TAIL_MAX_CHARS = 256


class _StreamBareCitationTail:
    """Strips bare ``citeturn...`` tokens from streamed text across chunk boundaries.

    Holds back a trailing word that may still grow into a citation token and remembers
    whether previously emitted text ended with a word character, so token boundaries
    match the non-stream ``BARE_OPENAI_CITATION_RE`` semantics.

    With ``json_escapes`` the text is a raw JSON fragment: escape sequences are judged
    by the character they decode to, and an incomplete trailing escape is held back.
    """

    def __init__(self, *, json_escapes: bool = False) -> None:
        self._json_escapes = json_escapes
        self._held = ""
        self._prev_is_word = False

    def _boundary_view(self, text: str) -> tuple[str, int]:
        """Return a same-length view of ``text`` for token boundary checks and the index
        where an incomplete trailing escape starts (``len(text)`` if there is none)."""
        if not self._json_escapes or "\\" not in text:
            return text, len(text)
        view: list[str] = []
        text_len = len(text)
        i = 0
        while i < text_len:
            if text[i] != "\\":
                view.append(text[i])
                i += 1
                continue
            if i + 1 >= text_len or (text[i + 1] == "u" and i + 6 > text_len):
                view.append(" " * (text_len - i))
                return "".join(view), i
            if text[i + 1] != "u":
                view.append("  ")
                i += 2
                continue
            hex_digits = text[i + 2 : i + 6]
            if _JSON_HEX4_RE.fullmatch(hex_digits) and _WORD_CHAR_RE.match(chr(int(hex_digits, 16))):
                view.append("_" * 6)
            else:
                view.append(" " * 6)
            i += 6
        return "".join(view), text_len

    def _strip(self, text: str, view: str) -> str:
        if "citeturn" not in text:
            return text
        context = "_" if self._prev_is_word else " "
        parts: list[str] = []
        last = 0
        for match in BARE_OPENAI_CITATION_RE.finditer(context + view):
            parts.append(text[last : match.start() - 1])
            last = match.end() - 1
        parts.append(text[last:])
        return "".join(parts)

    def feed(self, text: str) -> str:
        text = self._held + text
        view, cut = self._boundary_view(text)
        word_start = cut
        scan_limit = max(0, cut - _BARE_CITATION_TAIL_MAX_CHARS - 1)
        while word_start > scan_limit and _WORD_CHAR_RE.match(view[word_start - 1]):
            word_start -= 1
        word = view[word_start:cut]
        at_boundary = word_start > 0 or not self._prev_is_word
        if (
            word
            and at_boundary
            and len(word) <= _BARE_CITATION_TAIL_MAX_CHARS
            and ("cite".startswith(word) or word.startswith("cite"))
        ):
            cut = word_start
        self._held = text[cut:]
        cleaned = self._strip(text[:cut], view[:cut])
        if cut:
            self._prev_is_word = _WORD_CHAR_RE.match(view[cut - 1]) is not None
        return cleaned

    def flush(self) -> str:
        text = self._held
        self._held = ""
        view, _ = self._boundary_view(text)
        cleaned = self._strip(text, view)
        if text:
            self._prev_is_word = _WORD_CHAR_RE.match(view[-1]) is not None
        return cleaned


class StreamCitationFilter:
    """Stateful streaming filter that strips PUA citation blocks across chunk boundaries
    and materializes collected ``url_citation`` annotations before stream completion."""

    def __init__(self, *, max_buffer_chars: int = PUA_STREAM_BUFFER_MAX_CHARS) -> None:
        self._max_buffer_chars = max_buffer_chars
        self._inside_pua = False
        self._pua_buffer = ""
        self._citations_by_url: dict[str, UrlCitation] = {}
        self._citation_order: list[str] = []
        self._emitted_parts: list[str] = []
        self._emitted_chars = 0
        self._bare_tail = _StreamBareCitationTail()

    def _record_emitted(self, text: str) -> None:
        if not text:
            return
        remaining = _STREAM_EMITTED_TEXT_MAX_CHARS - self._emitted_chars
        if remaining <= 0:
            return
        if len(text) > remaining:
            text = text[:remaining]
        self._emitted_parts.append(text)
        self._emitted_chars += len(text)

    def _add_parsed_citations(self, citations: list[UrlCitation]) -> None:
        for citation in citations:
            existing = self._citations_by_url.get(citation.url)
            if existing is None:
                self._citations_by_url[citation.url] = citation
                self._citation_order.append(citation.url)
            elif existing.title is None and citation.title is not None:
                self._citations_by_url[citation.url] = citation

    def add_annotations(self, annotations: object) -> None:
        self._add_parsed_citations(extract_url_citations(annotations))

    def add_citations(self, citations: object) -> None:
        self._add_parsed_citations(extract_top_level_citations(citations))

    def feed_text(self, text: str) -> str:
        if not text:
            return ""

        if (
            not self._inside_pua
            and PUA_CITATION_START not in text
            and not PUA_CITATION_CHAR_RE.search(text)
            and "citeturn" not in text
        ):
            emitted = self._bare_tail.feed(text)
            self._record_emitted(emitted)
            return emitted

        out_parts: list[str] = []
        cursor = 0
        text_len = len(text)

        while cursor < text_len:
            if self._inside_pua:
                end_idx = text.find(PUA_CITATION_END, cursor)
                if end_idx == -1:
                    self._pua_buffer += text[cursor:]
                    if len(self._pua_buffer) > self._max_buffer_chars:
                        released = PUA_CITATION_CHAR_RE.sub("", self._pua_buffer)
                        if released:
                            out_parts.append(released)
                        self._pua_buffer = ""
                        self._inside_pua = False
                    break
                cursor = end_idx + 1
                self._pua_buffer = ""
                self._inside_pua = False
                continue

            start_idx = text.find(PUA_CITATION_START, cursor)
            if start_idx == -1:
                segment = PUA_CITATION_CHAR_RE.sub("", text[cursor:])
                if segment:
                    out_parts.append(segment)
                break

            if start_idx > cursor:
                segment = PUA_CITATION_CHAR_RE.sub("", text[cursor:start_idx])
                if segment:
                    out_parts.append(segment)
            self._inside_pua = True
            self._pua_buffer = PUA_CITATION_START
            cursor = start_idx + 1

        emitted = self._bare_tail.feed("".join(out_parts))
        if emitted:
            self._record_emitted(emitted)
        return emitted

    def flush(self, *, include_sources: bool = True) -> str:
        if self._inside_pua:
            self._inside_pua = False
            self._pua_buffer = ""

        tail = self._bare_tail.flush()
        self._record_emitted(tail)
        if not include_sources or not self._citation_order:
            return tail

        citations = [self._citations_by_url[url] for url in self._citation_order]
        self._citations_by_url.clear()
        self._citation_order.clear()

        emitted_text = "".join(self._emitted_parts)
        suffix = _format_sources_suffix(citations, emitted_text)
        if suffix:
            self._record_emitted(suffix)
        return tail + suffix


class StreamToolArgumentsCitationFilter:
    """Stateful streaming filter for JSON-encoded tool-call ``arguments`` deltas.

    Strips both literal UTF-8 (``\\ue200...\\ue201``) and JSON-escaped
    (``\\\\ue200...\\\\ue201``) PUA citation blocks across chunk boundaries.
    Tracks JSON structure so that, like ``sanitize_tool_call_arguments``, only string
    values are cleaned: object keys and JSON delimiters pass through unchanged.
    """

    def __init__(self, *, max_buffer_chars: int = PUA_STREAM_BUFFER_MAX_CHARS) -> None:
        self._max_buffer_chars = max_buffer_chars
        self._inside_pua = False
        self._pua_buffer = ""
        self._escape_tail = ""
        self._bare_tail = _StreamBareCitationTail(json_escapes=True)
        self._containers: list[str] = []
        self._expect_key = False
        self._in_string = False
        self._string_is_key = False
        self._escape_pending = False

    @staticmethod
    def _split_trailing_escape_prefix(text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        max_check = min(5, len(text))
        for length in range(max_check, 0, -1):
            suffix = text[-length:]
            lower = suffix.lower()
            if "\\ue20".startswith(lower):
                return text[:-length], suffix
        return text, ""

    def _release_pua_buffer(self) -> str:
        buf = self._pua_buffer
        self._pua_buffer = ""
        self._inside_pua = False
        if not buf or _JSON_PUA_UNCLOSED_CITATION_RE.match(buf):
            return ""
        return _JSON_PUA_ANY_RE.sub("", buf)

    def feed(self, text: str) -> str:
        out_parts: list[str] = []
        cursor = 0
        text_len = len(text)
        while cursor < text_len:
            if not self._in_string:
                char = text[cursor]
                if char == '"':
                    self._in_string = True
                    self._string_is_key = self._expect_key
                elif char in "{[":
                    self._containers.append(char)
                    self._expect_key = char == "{"
                elif char in "}]":
                    if self._containers:
                        self._containers.pop()
                    self._expect_key = False
                elif char == ",":
                    self._expect_key = bool(self._containers) and self._containers[-1] == "{"
                elif char == ":":
                    self._expect_key = False
                out_parts.append(char)
                cursor += 1
                continue

            end = cursor
            if self._escape_pending:
                self._escape_pending = False
                end += 1
            closed = False
            while end < text_len:
                special = _JSON_STRING_SPECIAL_RE.search(text, end)
                if special is None:
                    end = text_len
                    break
                end = special.start()
                if text[end] == '"':
                    closed = True
                    break
                if end + 1 >= text_len:
                    self._escape_pending = True
                    end = text_len
                    break
                end += 2

            segment = text[cursor:end]
            if self._string_is_key:
                out_parts.append(segment)
            elif segment:
                out_parts.append(self._feed_value(segment))
            cursor = end
            if closed:
                if not self._string_is_key:
                    out_parts.append(self._end_value())
                out_parts.append('"')
                self._in_string = False
                self._expect_key = False
                cursor += 1
        return "".join(out_parts)

    def flush(self) -> str:
        if self._in_string and not self._string_is_key:
            return self._end_value()
        return ""

    def _feed_value(self, text: str) -> str:
        combined = self._escape_tail + text
        self._escape_tail = ""

        if (
            not self._inside_pua
            and not _JSON_PUA_ANY_RE.search(combined)
            and "citeturn" not in combined
        ):
            safe, tail = self._split_trailing_escape_prefix(combined)
            self._escape_tail = tail
            return self._bare_tail.feed(safe)

        safe, tail = self._split_trailing_escape_prefix(combined)
        self._escape_tail = tail
        if not safe:
            return ""

        out_parts: list[str] = []
        cursor = 0
        text_len = len(safe)

        while cursor < text_len:
            if self._inside_pua:
                end_match = _JSON_PUA_END_RE.search(safe, cursor)
                if end_match is None:
                    self._pua_buffer += safe[cursor:]
                    if len(self._pua_buffer) > self._max_buffer_chars:
                        released = self._release_pua_buffer()
                        if released:
                            out_parts.append(released)
                    break
                cursor = end_match.end()
                self._pua_buffer = ""
                self._inside_pua = False
                continue

            start_match = _JSON_PUA_START_RE.search(safe, cursor)
            if start_match is None:
                segment = _JSON_PUA_ANY_RE.sub("", safe[cursor:])
                if segment:
                    out_parts.append(segment)
                break

            if start_match.start() > cursor:
                segment = _JSON_PUA_ANY_RE.sub("", safe[cursor:start_match.start()])
                if segment:
                    out_parts.append(segment)
            self._inside_pua = True
            self._pua_buffer = start_match.group(0)
            cursor = start_match.end()

        return self._bare_tail.feed("".join(out_parts))

    def _end_value(self) -> str:
        tail = self._escape_tail
        self._escape_tail = ""
        if self._inside_pua:
            self._pua_buffer += tail
            tail = self._release_pua_buffer()
        released = self._bare_tail.feed(tail) + self._bare_tail.flush()
        self._bare_tail = _StreamBareCitationTail(json_escapes=True)
        return released


def sanitize_openai_response_citations(response_data: dict, requested_model: str) -> None:
    choices = response_data.get("choices")
    if not isinstance(choices, list):
        return

    top_level_citations = response_data.get("citations")
    for choice in choices:
        if not isinstance(choice, dict):
            continue

        message = choice.get("message")
        if not isinstance(message, dict):
            continue

        content = message.get("content")
        if isinstance(content, str):
            annotations = message.get("annotations")
            if annotations is None:
                annotations = choice.get("annotations")

            sanitized_content = resolve_text_citations(
                content,
                annotations,
                extra_citations=top_level_citations,
            )
            if sanitized_content != content:
                logging.info(
                    "Sanitized citations/PUA markers in non-stream response content for model '%s'.",
                    requested_model,
                )
                message["content"] = sanitized_content

        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                fn = tool_call.get("function")
                if not isinstance(fn, dict):
                    continue
                raw_args = fn.get("arguments")
                if not isinstance(raw_args, str):
                    continue
                sanitized_args = sanitize_tool_call_arguments(raw_args)
                if sanitized_args != raw_args:
                    logging.info(
                        "Sanitized citations/PUA markers in non-stream tool_call arguments for model '%s'.",
                        requested_model,
                    )
                    fn["arguments"] = sanitized_args
