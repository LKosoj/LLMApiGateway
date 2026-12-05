"""Validate a chat response against the client's ``response_format`` JSON schema.

Enabled per fallback rule (``validate_response_schema``). The schema comes
from the request only; a response that fails is a ``schema_mismatch``
model-behavior failure and the dispatcher moves on to the next model.
"""

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import anyio
import re
import re._compiler as sre_compiler
import re._constants as sre_constants
import re._parser as sre_parser

import regex
from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import ValidationError, best_match
from referencing import Registry, Resource
from referencing.exceptions import NoSuchResource, Unresolvable
from referencing.jsonschema import DRAFT202012

from ..chat.model_behavior import (
    ModelBehaviorFailureDetail,
    _extract_anthropic_block_text,
    _extract_openai_message_text,
)
from ..chat.sanitizers import extract_sanitized_json_object_content

# Upper bound for a fully buffered stream; a larger answer fails the attempt
# as ``stream_probe_overflow`` (the model is not to blame for its size).
RESPONSE_SCHEMA_STREAM_MAX_BYTES = 8 * 1024 * 1024
# Per-match budget for a client-supplied regular expression. The stdlib ``re``
# holds the GIL while backtracking, so a pattern like ``^(a+)+$`` would stall
# the event loop even from a worker thread; ``regex`` with ``concurrent=True``
# releases the GIL and gives up after the timeout.
RESPONSE_SCHEMA_REGEX_TIMEOUT_SECONDS = 0.25
# Time all regular expressions of one validate_response_text() call may spend
# matching, so many values each just under the per-match timeout cannot add
# up. Only time inside regex.search counts: a large valid answer or a busy
# worker pool must not fail the check.
RESPONSE_SCHEMA_REGEX_BUDGET_SECONDS = 1.0
# Upper bound for the serialized schema; compiling it costs time per byte.
RESPONSE_SCHEMA_MAX_BYTES = 256 * 1024
# Upper bound for the summed expanded size of all regular expressions of one
# schema. ``regex`` unrolls the lower bound of counted repeats while compiling,
# so ``a{4294967294}`` would allocate gigabytes; 100k expanded nodes cost about
# 25 MB and 20 ms.
RESPONSE_SCHEMA_REGEX_MAX_EXPANDED_SIZE = 100_000
_DRAFT_2020_12_URIS = frozenset(
    {"https://json-schema.org/draft/2020-12/schema", "https://json-schema.org/draft/2020-12/schema#"}
)

logger = logging.getLogger(__name__)

_FAILURE_REASON_MAX_CHARS = 300
_VALIDATOR_CACHE_MAX_ENTRIES = 128
# Summed expanded size of the compiled patterns the cache may keep alive.
_VALIDATOR_CACHE_MAX_EXPANDED_SIZE = 2_000_000
_validator_cache: "OrderedDict[str, CompiledResponseSchema]" = OrderedDict()
# Compilation runs in worker threads, so the cache is shared between them.
_validator_cache_lock = threading.Lock()
# Precompiled patterns of the validate_response_text() call in progress.
_compiled_patterns: ContextVar[Mapping[str, Any] | None] = ContextVar("response_schema_compiled_patterns", default=None)
# Seconds already spent in regex.search by the validate_response_text() call
# in progress (a one-item list so the matcher can add to it).
_regex_time_spent: ContextVar[list[float] | None] = ContextVar("response_schema_regex_time_spent", default=None)
# Dedicated pool for schema compilation and response checks so they cannot
# exhaust the default worker-thread limiter shared with the rest of the gateway.
RESPONSE_SCHEMA_LIMITER = anyio.CapacityLimiter(4)


class InvalidResponseSchemaError(ValueError):
    """The request carries a JSON schema that is not a valid Draft 2020-12 schema."""


@dataclass(frozen=True, slots=True)
class CompiledResponseSchema:
    """A validator plus the patterns it matches with, compiled once.

    The patterns bypass the ``regex`` module cache (up to 500 entries, each
    possibly tens of megabytes), so their memory lives and dies with this
    object and the bounded validator cache.
    """

    validator: Any
    patterns: Mapping[str, Any]
    expanded_size: int


class _RegexTimeout(Exception):
    def __init__(self, pattern: str) -> None:
        super().__init__(pattern)
        self.pattern = pattern


def _regex_search(pattern: str, text: str) -> bool:
    timeout = RESPONSE_SCHEMA_REGEX_TIMEOUT_SECONDS
    time_spent = _regex_time_spent.get()
    if time_spent is not None:
        remaining = RESPONSE_SCHEMA_REGEX_BUDGET_SECONDS - time_spent[0]
        if remaining <= 0:
            raise _RegexTimeout(pattern)
        timeout = min(timeout, remaining)
    patterns = _compiled_patterns.get()
    compiled = patterns.get(pattern) if patterns is not None else None
    if compiled is None:
        # Every pattern is compiled and size-checked by _check_document();
        # compiling here would skip that check.
        raise RuntimeError(f"response schema pattern {pattern!r} was not precompiled")
    started = time.monotonic()
    try:
        return compiled.search(text, timeout=timeout, concurrent=True) is not None
    except TimeoutError:
        raise _RegexTimeout(pattern) from None
    finally:
        if time_spent is not None:
            time_spent[0] += time.monotonic() - started


# Replacements for the jsonschema keywords that run regular expressions,
# keeping their semantics and messages.
def _pattern_keyword(validator, pattern, instance, schema):
    if validator.is_type(instance, "string") and not _regex_search(pattern, instance):
        yield ValidationError(f"{instance!r} does not match {pattern!r}")


def _pattern_properties_keyword(validator, pattern_properties, instance, schema):
    if not validator.is_type(instance, "object"):
        return
    for pattern, subschema in pattern_properties.items():
        for key, value in instance.items():
            if _regex_search(pattern, key):
                yield from validator.descend(value, subschema, path=key, schema_path=pattern)


def _additional_properties_keyword(validator, additional, instance, schema):
    if not validator.is_type(instance, "object"):
        return
    properties = schema.get("properties", {})
    patterns = list(schema.get("patternProperties", {}))
    extras = [
        key
        for key in instance
        if key not in properties and not any(_regex_search(pattern, key) for pattern in patterns)
    ]
    if validator.is_type(additional, "object"):
        for extra in extras:
            yield from validator.descend(instance[extra], additional, path=extra)
    elif not additional and extras:
        joined = ", ".join(repr(extra) for extra in sorted(extras, key=str))
        if patterns:
            verb = "does" if len(extras) == 1 else "do"
            yield ValidationError(
                f"{joined} {verb} not match any of the regexes: {', '.join(repr(p) for p in sorted(patterns))}"
            )
        else:
            verb = "was" if len(extras) == 1 else "were"
            yield ValidationError(f"Additional properties are not allowed ({joined} {verb} unexpected)")


_ResponseSchemaValidator = validators.extend(
    Draft202012Validator,
    {
        "pattern": _pattern_keyword,
        "patternProperties": _pattern_properties_keyword,
        "additionalProperties": _additional_properties_keyword,
    },
)


def extract_response_schema(request_body_json: object) -> dict | bool | None:
    """Return the ``response_format`` JSON schema, or ``None`` when there is none.

    Understands the OpenAI form ``{"type": "json_schema", "json_schema":
    {"schema": ...}}`` and the flat form ``{"type": "json_schema", "schema":
    ...}`` copied from Anthropic ``output_config.format``.
    """
    if not isinstance(request_body_json, dict):
        return None
    response_format = request_body_json.get("response_format")
    if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
        return None
    container = response_format.get("json_schema")
    if not isinstance(container, dict):
        container = response_format
    if "schema" not in container:
        return None
    schema = container["schema"]
    if not isinstance(schema, (dict, bool)):
        raise InvalidResponseSchemaError("schema must be a JSON object")
    return schema


def compile_response_schema(schema: dict | bool) -> CompiledResponseSchema:
    """Check the schema and return a cached validator for it."""
    try:
        canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except RecursionError:
        raise InvalidResponseSchemaError("schema is nested too deeply") from None
    encoded = canonical.encode("utf-8")
    if len(encoded) > RESPONSE_SCHEMA_MAX_BYTES:
        raise InvalidResponseSchemaError(f"schema is larger than {RESPONSE_SCHEMA_MAX_BYTES} bytes")
    cache_key = hashlib.sha256(encoded).hexdigest()
    with _validator_cache_lock:
        compiled = _validator_cache.get(cache_key)
        if compiled is not None:
            _validator_cache.move_to_end(cache_key)
            return compiled
    try:
        compiled = _build_validator(schema)
    except RecursionError:
        raise InvalidResponseSchemaError("schema is nested too deeply") from None
    with _validator_cache_lock:
        _validator_cache[cache_key] = compiled
        _validator_cache.move_to_end(cache_key)
        cached_size = sum(entry.expanded_size for entry in _validator_cache.values())
        while len(_validator_cache) > 1 and (
            len(_validator_cache) > _VALIDATOR_CACHE_MAX_ENTRIES or cached_size > _VALIDATOR_CACHE_MAX_EXPANDED_SIZE
        ):
            _evicted_key, evicted = _validator_cache.popitem(last=False)
            cached_size -= evicted.expanded_size
    return compiled


def _build_validator(schema: dict | bool) -> CompiledResponseSchema:
    patterns, expanded_size = _check_document(schema)
    if isinstance(schema, dict) and "$schema" in schema:
        # Without $schema the whole document, "#" included, is validated by
        # the patched 2020-12 class; jsonschema picks the stock class (stdlib
        # ``re``) for any resource that declares a dialect.
        schema = {key: value for key, value in schema.items() if key != "$schema"}
    # Meta-schema check without check_schema(): its format checker compiles
    # every pattern through re.compile, filling the stdlib cache (512 entries,
    # no size bound). _check_document() already compiled them uncached.
    meta_error = best_match(_META_SCHEMA_VALIDATOR.iter_errors(schema))
    if meta_error is not None:
        raise InvalidResponseSchemaError(_truncate(meta_error.message))
    resource = DRAFT202012.create_resource(schema)
    try:
        # A malformed $id (e.g. "http://[bad") makes urljoin raise ValueError.
        registry = Registry(retrieve=_refuse_retrieval).with_resource(resource.id() or "", resource).crawl()
        visited_subschemas = _resolve_all_refs(registry, resource)
    except Unresolvable as exc:
        raise InvalidResponseSchemaError(_truncate(f"unresolvable reference: {exc}")) from None
    except ValueError as exc:
        raise InvalidResponseSchemaError(_truncate(f"invalid schema identifier: {exc}")) from None
    _reject_hidden_references(schema, visited_subschemas)
    return CompiledResponseSchema(
        validator=_ResponseSchemaValidator(schema, registry=registry),
        patterns=patterns,
        expanded_size=expanded_size,
    )


_META_SCHEMA_VALIDATOR = Draft202012Validator(Draft202012Validator.META_SCHEMA)


def _refuse_retrieval(uri: str) -> Resource:
    # A client schema must be self-contained: the gateway never fetches URLs.
    raise NoSuchResource(ref=uri)


def _resolve_all_refs(registry: Registry, resource: Resource) -> set[int]:
    """Resolve every ``$ref``/``$dynamicRef`` up front; raises ``Unresolvable``.

    A broken reference would otherwise surface only while validating the
    model answer, after the upstream call was already made and paid for.
    Returns the ``id()`` of every subschema object it checked.
    """
    visited: set[int] = set()
    stack = [(registry.resolver(base_uri=resource.id() or ""), resource)]
    while stack:
        resolver, current = stack.pop()
        resolver = resolver.in_subresource(current)
        contents = current.contents
        if isinstance(contents, dict):
            visited.add(id(contents))
            for keyword in ("$ref", "$dynamicRef"):
                reference = contents.get(keyword)
                if isinstance(reference, str):
                    resolver.lookup(reference)
        stack.extend((resolver, subresource) for subresource in current.subresources())
    return visited


def _reject_hidden_references(schema: dict | bool, visited_subschemas: set[int]) -> None:
    """Reject a reference that sits outside the subschemas checked above.

    Reached through a ``$ref`` such as ``#/x-foo``, it would be resolved only
    at validation time, against a registry that also holds the official
    meta-schemas; those declare ``$schema`` and switch jsonschema to the stock
    validator class with the stdlib ``re``.
    """
    stack: list[object] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        stack.extend(node.values())
        if ("$ref" in node or "$dynamicRef" in node) and id(node) not in visited_subschemas:
            raise InvalidResponseSchemaError("$ref and $dynamicRef are allowed only inside subschemas")


def _check_document(schema: dict | bool) -> tuple[dict[str, Any], int]:
    """Check every object of the schema document, whatever keyword holds it.

    A ``$ref`` can point anywhere in the document (``#``, ``#/x-foo/p``,
    ``#/const``), so walking only the subschemas jsonschema knows about is not
    enough. The walk is deliberately strict: a ``$schema`` key or a regex
    keyword that is really data inside ``const``/``enum`` is treated the same.
    Returns the compiled patterns and their summed expanded size.
    """
    if isinstance(schema, dict):
        root_dialect = schema.get("$schema")
        if root_dialect is not None and root_dialect not in _DRAFT_2020_12_URIS:
            raise InvalidResponseSchemaError("only the Draft 2020-12 $schema is supported")
    has_pattern_properties = False
    has_unevaluated_properties = False
    expanded_size = 0
    compiled_patterns: dict[str, Any] = {}
    stack: list[object] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        stack.extend(node.values())
        if node is not schema and "$schema" in node:
            raise InvalidResponseSchemaError("$schema is allowed only at the schema root")
        patterns: list[object] = [node.get("pattern")]
        pattern_properties = node.get("patternProperties")
        if isinstance(pattern_properties, dict) and pattern_properties:
            has_pattern_properties = True
            patterns.extend(pattern_properties)
        has_unevaluated_properties |= "unevaluatedProperties" in node
        for pattern in patterns:
            if not isinstance(pattern, str) or pattern in compiled_patterns:
                continue
            expanded_size += _estimate_expanded_size(pattern)
            if expanded_size > RESPONSE_SCHEMA_REGEX_MAX_EXPANDED_SIZE:
                raise InvalidResponseSchemaError(
                    _truncate(f"regular expressions are too large once counted repeats are expanded ({pattern!r})")
                )
            try:
                compiled_patterns[pattern] = _compile_uncached(pattern)
            except regex.error as exc:
                raise InvalidResponseSchemaError(_truncate(f"invalid regular expression {pattern!r}: {exc}")) from None
    if has_pattern_properties and has_unevaluated_properties:
        # jsonschema matches patternProperties with the stdlib ``re`` while
        # computing unevaluatedProperties, outside the timeout above.
        raise InvalidResponseSchemaError("unevaluatedProperties combined with patternProperties is not supported")
    return compiled_patterns, expanded_size


def _compile_uncached(pattern: str) -> regex.Pattern:
    # cache_pattern=False still records the pattern in regex's unbounded
    # _locale_sensitive dict; drop the entry unless someone else added it.
    locale_key = (str, pattern)
    with regex._main._cache_lock:
        known = locale_key in regex._main._locale_sensitive
        try:
            return regex.compile(pattern, cache_pattern=False)
        finally:
            if not known:
                regex._main._locale_sensitive.pop(locale_key, None)


def _estimate_expanded_size(pattern: str) -> int:
    """Upper estimate of the nodes ``regex`` creates when unrolling counted repeats.

    Works on the stdlib parse tree (comments and verbose-mode text are
    already gone there), never compiling with ``regex``. Each node counts as
    one, a character class as one plus its members, and a repeat multiplies its body by the lower bound: ``regex`` unrolls
    the mandatory copies, the optional tail stays a loop. A pattern the stdlib
    parser or compiler rejects raises ``InvalidResponseSchemaError``, keeping
    the stdlib-syntax rule of jsonschema's ``format: regex`` check.
    """
    try:
        parsed = sre_parser.parse(pattern)
        # Same strictness as the "format: regex" check of jsonschema, but
        # without the re module cache. Counted repeats are not unrolled here.
        sre_compiler.compile(pattern, 0)
    except (re.error, OverflowError, RecursionError) as exc:
        raise InvalidResponseSchemaError(_truncate(f"invalid regular expression {pattern!r}: {exc}")) from None
    return _parsed_size(parsed)


_REPEAT_OPCODES = frozenset({sre_constants.MAX_REPEAT, sre_constants.MIN_REPEAT, sre_constants.POSSESSIVE_REPEAT})


def _parsed_size(items: object) -> int:
    total = 0
    for opcode, argument in items:  # type: ignore[attr-defined]
        if opcode in _REPEAT_OPCODES:
            lower, _upper, body = argument
            total += max(lower, 1) * _parsed_size(body)
        elif opcode == sre_constants.IN:
            # A character class is copied whole on every unrolled repeat;
            # its member list is the only argument of unbounded length.
            total += 1 + len(argument)
        else:
            total += 1 + sum(_parsed_size(nested) for nested in _nested_subpatterns(argument))
    return total


def _nested_subpatterns(argument: object):
    if isinstance(argument, sre_parser.SubPattern):
        yield argument
    elif isinstance(argument, (list, tuple)):
        for item in argument:
            yield from _nested_subpatterns(item)


def response_validator_for_request(request_body_json: object) -> CompiledResponseSchema | None:
    """Validator for the request's schema; ``None`` when the request has no schema."""
    schema = extract_response_schema(request_body_json)
    if schema is None:
        return None
    return compile_response_schema(schema)


async def response_validator_for_request_async(request_body_json: object) -> CompiledResponseSchema | None:
    """``response_validator_for_request`` off the event loop: compiling a large schema takes a while."""
    return await anyio.to_thread.run_sync(
        response_validator_for_request, request_body_json, limiter=RESPONSE_SCHEMA_LIMITER
    )


def extract_non_stream_response_text(response_data: object, *, is_anthropic_provider: bool) -> str | None:
    """Assistant text of a non-stream response.

    ``None`` means the response is not subject to the schema: it is a tool
    call or not a recognizable response at all. A refusal is checked like
    any other answer and fails.
    """
    if not isinstance(response_data, dict):
        return None
    if is_anthropic_provider:
        content_blocks = response_data.get("content")
        if not isinstance(content_blocks, list):
            return None
        has_tool_use = any(isinstance(block, dict) and block.get("type") == "tool_use" for block in content_blocks)
        if has_tool_use or response_data.get("stop_reason") == "tool_use":
            return None
        return _extract_anthropic_block_text(content_blocks, "text", "text")
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    first_choice = choices[0]
    message = first_choice.get("message")
    if not isinstance(message, dict):
        return None
    if message.get("tool_calls") or message.get("function_call") or first_choice.get("finish_reason") == "tool_calls":
        return None
    return _extract_openai_message_text(message.get("content"))


def validate_response_text(compiled: CompiledResponseSchema, text: str) -> ModelBehaviorFailureDetail | None:
    """``None`` when the text is JSON matching the schema, else the failure.

    Empty text is ``empty_completion`` and non-JSON text ``format_ignored``,
    the same classes the non-stream degenerate-response check uses.
    """
    if not text.strip():
        return ModelBehaviorFailureDetail(
            "Model returned an empty completion with no tool call.",
            behavior_class="empty_completion",
        )
    time_spent_token = _regex_time_spent.set([0.0])
    patterns_token = _compiled_patterns.set(compiled.patterns)
    try:
        sanitized = extract_sanitized_json_object_content(text)
        if sanitized is None:
            return ModelBehaviorFailureDetail(
                "Model ignored the requested JSON response_format.",
                behavior_class="format_ignored",
            )
        instance: Any = json.loads(sanitized)
        error = best_match(compiled.validator.iter_errors(instance))
    except Unresolvable as exc:
        # The schema is at fault, not the model: no point trying the next one.
        raise InvalidResponseSchemaError(_truncate(f"unresolvable reference: {exc}")) from None
    except _RegexTimeout as exc:
        logger.warning(
            "Response schema regular expression %r timed out (per-match %ss, per-check budget %ss); "
            "treating the answer as a mismatch.",
            exc.pattern,
            RESPONSE_SCHEMA_REGEX_TIMEOUT_SECONDS,
            RESPONSE_SCHEMA_REGEX_BUDGET_SECONDS,
        )
        return ModelBehaviorFailureDetail(
            _truncate(f"Response does not match JSON schema: regular expression {exc.pattern!r} timed out."),
            behavior_class="schema_mismatch",
        )
    except RecursionError:
        return ModelBehaviorFailureDetail(
            "Response does not match JSON schema: the answer is nested too deeply to validate.",
            behavior_class="schema_mismatch",
        )
    finally:
        _regex_time_spent.reset(time_spent_token)
        _compiled_patterns.reset(patterns_token)
    if error is None:
        return None
    return ModelBehaviorFailureDetail(
        _truncate(f"Response does not match JSON schema at {error.json_path}: {error.message}"),
        behavior_class="schema_mismatch",
    )


def _truncate(message: str) -> str:
    if len(message) <= _FAILURE_REASON_MAX_CHARS:
        return message
    return message[: _FAILURE_REASON_MAX_CHARS - 3] + "..."
