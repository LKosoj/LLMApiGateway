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
    """Strip OpenAI Private Use Area citation blocks and stray PUA marker characters."""
    if not text or not PUA_CITATION_CHAR_RE.search(text):
        return text
    cleaned = PUA_CITATION_BLOCK_RE.sub("", text)
    if PUA_CITATION_START in cleaned:
        cleaned = PUA_CITATION_UNCLOSED_TAIL_RE.sub("", cleaned)
    return PUA_CITATION_CHAR_RE.sub("", cleaned)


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
    if not parsed_annotations and not parsed_extra and not PUA_CITATION_CHAR_RE.search(text):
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

        if not self._inside_pua and PUA_CITATION_START not in text and not PUA_CITATION_CHAR_RE.search(text):
            self._record_emitted(text)
            return text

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

        emitted = "".join(out_parts)
        if emitted:
            self._record_emitted(emitted)
        return emitted

    def flush(self, *, include_sources: bool = True) -> str:
        if self._inside_pua:
            self._inside_pua = False
            self._pua_buffer = ""

        if not include_sources or not self._citation_order:
            return ""

        citations = [self._citations_by_url[url] for url in self._citation_order]
        self._citations_by_url.clear()
        self._citation_order.clear()

        emitted_text = "".join(self._emitted_parts)
        suffix = _format_sources_suffix(citations, emitted_text)
        if suffix:
            self._record_emitted(suffix)
        return suffix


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
        if not isinstance(content, str):
            continue

        annotations = message.get("annotations")
        if annotations is None:
            annotations = choice.get("annotations")

        sanitized_content = resolve_text_citations(
            content,
            annotations,
            extra_citations=top_level_citations,
        )
        if sanitized_content == content:
            continue

        logging.info("Sanitized citations/PUA markers in non-stream response content for model '%s'.", requested_model)
        message["content"] = sanitized_content
