import json
from collections.abc import AsyncIterator

import pytest
import regex
from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.streaming import buffer_stream_for_validation
from llm_gateway_core.services import response_schema_validation as rsv
from llm_gateway_core.services.response_schema_validation import (
    InvalidResponseSchemaError,
    compile_response_schema,
    extract_non_stream_response_text,
    extract_response_schema,
    response_validator_for_request,
    validate_response_text,
)
from tests._async_compat import run_async


SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "temp": {"type": "number"}},
    "required": ["city", "temp"],
    "additionalProperties": False,
}


def _openai_request(schema: object) -> dict:
    return {
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "w", "schema": schema}},
    }


def test_extract_schema_openai_and_flat_forms() -> None:
    assert extract_response_schema(_openai_request(SCHEMA)) == SCHEMA
    # Anthropic output_config.format is copied as-is into response_format.
    flat = {"response_format": {"type": "json_schema", "schema": SCHEMA}}
    assert extract_response_schema(flat) == SCHEMA


def test_extract_schema_absent_or_json_object() -> None:
    assert extract_response_schema({"messages": []}) is None
    assert extract_response_schema({"response_format": {"type": "json_object"}}) is None
    assert extract_response_schema({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}) is None


def test_non_object_schema_is_invalid() -> None:
    with pytest.raises(InvalidResponseSchemaError):
        extract_response_schema(_openai_request("not-a-schema"))


def test_invalid_schema_raises() -> None:
    with pytest.raises(InvalidResponseSchemaError):
        compile_response_schema({"type": "no-such-type"})


def test_compile_caches_by_canonical_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rsv, "_validator_cache", type(rsv._validator_cache)())
    calls = []
    original = rsv._build_validator
    monkeypatch.setattr(rsv, "_build_validator", lambda schema: calls.append(schema) or original(schema))
    first = compile_response_schema({"type": "object", "required": ["a"]})
    second = compile_response_schema({"required": ["a"], "type": "object"})
    assert first is second
    assert len(calls) == 1


def test_compiled_patterns_bypass_the_regex_module_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rsv, "_validator_cache", type(rsv._validator_cache)())
    module_cache_size = len(regex._main._cache)
    for index in range(20):
        compiled = compile_response_schema(
            {"type": "object", "properties": {"v": {"type": "string", "pattern": f"^x{index}a{{3}}$"}}}
        )
        assert validate_response_text(compiled, json.dumps({"v": f"x{index}aaa"})) is None
        assert validate_response_text(compiled, json.dumps({"v": "nope"})) is not None
    assert len(regex._main._cache) == module_cache_size


def test_schema_check_bypasses_the_re_module_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    import re

    monkeypatch.setattr(rsv, "_validator_cache", type(rsv._validator_cache)())
    before = (len(re._cache), len(re._cache2))
    for index in range(20):
        compile_response_schema({"type": "string", "pattern": f"^z{index}[a-c]{{2}}$"})
    assert (len(re._cache), len(re._cache2)) == before


def test_schema_check_does_not_grow_regex_locale_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rsv, "_validator_cache", type(rsv._validator_cache)())
    shared = "^shared[0-9]$"
    regex.compile(shared)
    before = len(regex._main._locale_sensitive)
    for index in range(30):
        compile_response_schema(
            {"type": "object", "properties": {"a": {"pattern": f"^q{index}[a-c]+$"}, "b": {"pattern": shared}}}
        )
    assert len(regex._main._locale_sensitive) == before
    assert (str, shared) in regex._main._locale_sensitive


def test_malformed_root_id_is_invalid_schema() -> None:
    with pytest.raises(InvalidResponseSchemaError, match="invalid schema identifier"):
        compile_response_schema({"$id": "http://[bad", "type": "object"})


def test_stdlib_compiler_strictness_is_kept() -> None:
    # Variable-width look-behind: regex accepts it, the stdlib compiler does not.
    with pytest.raises(InvalidResponseSchemaError, match="invalid regular expression"):
        compile_response_schema({"type": "string", "pattern": "(?<=a+)b"})


def test_validator_cache_is_bounded_by_expanded_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rsv, "_validator_cache", type(rsv._validator_cache)())
    monkeypatch.setattr(rsv, "_VALIDATOR_CACHE_MAX_EXPANDED_SIZE", 25_000)
    for index in range(10):
        compile_response_schema({"type": "string", "pattern": f"^y{index}a{{9000}}$"})
        cached_size = sum(entry.expanded_size for entry in rsv._validator_cache.values())
        assert cached_size <= 25_000
    # The newest schemas stay, the oldest were evicted.
    assert 1 <= len(rsv._validator_cache) < 10


def test_valid_and_invalid_text() -> None:
    validator = response_validator_for_request(_openai_request(SCHEMA))
    assert validate_response_text(validator, '{"city": "Paris", "temp": 21}') is None
    failure = validate_response_text(validator, '{"city": "Paris", "temp": "warm"}')
    assert failure is not None
    assert failure.behavior_class == "schema_mismatch"
    assert "$.temp" in failure
    assert len(failure) <= 300


def test_fenced_and_think_wrapped_json_passes() -> None:
    validator = compile_response_schema(SCHEMA)
    assert validate_response_text(validator, '```json\n{"city": "Paris", "temp": 1}\n```') is None
    assert validate_response_text(validator, '<think>hmm</think>{"city": "Paris", "temp": 1}') is None


def test_non_json_text_is_format_ignored_and_empty_is_empty_completion() -> None:
    validator = compile_response_schema(SCHEMA)
    failure = validate_response_text(validator, "sunny")
    assert failure is not None and failure.behavior_class == "format_ignored"
    empty = validate_response_text(validator, "  \n")
    assert empty is not None and empty.behavior_class == "empty_completion"


def test_internal_refs_compile_and_validate() -> None:
    schema = {
        "$id": "https://schemas.example/weather",
        "type": "object",
        "properties": {"city": {"$ref": "#/$defs/name"}},
        "required": ["city"],
        "$defs": {"name": {"type": "string"}},
    }
    validator = compile_response_schema(schema)
    assert validate_response_text(validator, '{"city": "Paris"}') is None
    failure = validate_response_text(validator, '{"city": 1}')
    assert failure is not None and failure.behavior_class == "schema_mismatch"


@pytest.mark.parametrize(
    "ref",
    ["#/$defs/missing", "https://schemas.example/remote.json", "other.json"],
)
def test_unresolvable_ref_is_invalid_schema(ref: str) -> None:
    with pytest.raises(InvalidResponseSchemaError, match="unresolvable reference"):
        compile_response_schema({"type": "object", "properties": {"a": {"$ref": ref}}})


def test_regex_timeout_is_schema_mismatch_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    import time

    validator = compile_response_schema({"type": "object", "properties": {"a": {"pattern": "^(a|aa)+$"}}})
    started = time.monotonic()
    with caplog.at_level("WARNING", logger=rsv.__name__):
        failure = validate_response_text(validator, '{"a": "' + "a" * 40 + '!"}')
    assert time.monotonic() - started < 1
    assert failure is not None and failure.behavior_class == "schema_mismatch"
    assert "timed out" in str(failure)
    assert any("timed out" in record.getMessage() for record in caplog.records)


def test_redos_values_are_cut_by_the_shared_budget() -> None:
    import time

    assert rsv.RESPONSE_SCHEMA_REGEX_TIMEOUT_SECONDS == 0.25
    assert rsv.RESPONSE_SCHEMA_REGEX_BUDGET_SECONDS == 1.0
    validator = compile_response_schema(
        {"type": "object", "properties": {"v": {"type": "array", "items": {"pattern": "^(a|aa)+$"}}}}
    )
    started = time.monotonic()
    failure = validate_response_text(validator, json.dumps({"v": ["a" * 40 + "!"] * 10}))
    assert time.monotonic() - started < rsv.RESPONSE_SCHEMA_REGEX_BUDGET_SECONDS + 0.5
    assert failure is not None and failure.behavior_class == "schema_mismatch"


def test_pattern_keywords_keep_jsonschema_semantics() -> None:
    validator = compile_response_schema(
        {
            "type": "object",
            "properties": {
                "phone": {"type": "string", "pattern": "^(?:\\+7)?\\d{10}$"},
                "code": {"type": "string", "pattern": "[A-Z]{2}"},
            },
            "patternProperties": {"^x-[a-z]+$": {"type": "integer"}},
            "additionalProperties": False,
        }
    )
    assert validate_response_text(validator, '{"phone": "+79991234567", "code": "zzAB", "x-id": 1}') is None
    for text in (
        '{"phone": "12345"}',
        '{"code": "ab"}',
        '{"x-id": "one"}',
        '{"other": 1}',
    ):
        failure = validate_response_text(validator, text)
        assert failure is not None and failure.behavior_class == "schema_mismatch", text
    failure = validate_response_text(validator, '{"other": 1}')
    assert "do not match any of the regexes" in str(failure) or "does not match any of the regexes" in str(failure)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "pattern": "("},
        {"type": "object", "patternProperties": {"([": {}}},
        {"type": "object", "patternProperties": {"^a": {}}, "unevaluatedProperties": False},
    ],
)
def test_bad_or_unsupported_patterns_are_invalid_schema(schema: dict) -> None:
    with pytest.raises(InvalidResponseSchemaError):
        compile_response_schema(schema)


def test_buffer_stream_reports_done_terminal() -> None:
    chunk = b'data: {"choices":[{"index":0,"delta":{"content":"{}"}}]}\n\n'

    async def scenario() -> tuple[bool, bool]:
        *_rest, with_done = await buffer_stream_for_validation(
            _stream([chunk, b"data: [DONE]\n\n"]), is_anthropic_provider=False, max_buffered_bytes=1024
        )
        *_rest, without_done = await buffer_stream_for_validation(
            _stream([chunk]), is_anthropic_provider=False, max_buffered_bytes=1024
        )
        return with_done, without_done

    assert run_async(scenario()) == (True, False)


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"y": {"$schema": "http://json-schema.org/draft-07/schema#", "pattern": "^(a|a)*$"}}},
        {"$defs": {"p": {"$schema": "https://json-schema.org/draft/2020-12/schema"}}, "$ref": "#/$defs/p"},
        {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object"},
    ],
)
def test_foreign_or_nested_dialect_is_invalid_schema(schema: dict) -> None:
    with pytest.raises(InvalidResponseSchemaError, match=r"\$schema"):
        compile_response_schema(schema)


S2020 = "https://json-schema.org/draft/2020-12/schema"
EVIL_PATTERN = "^(a|a)*$"


def test_ref_to_root_with_root_dialect_uses_patched_regex() -> None:
    import time

    # With the root $schema kept, "#" would resolve to a resource that
    # declares a dialect and jsonschema would switch to the stdlib ``re``.
    validator = compile_response_schema(
        {"$schema": S2020, "type": ["object", "string"], "properties": {"y": {"$ref": "#"}}, "pattern": EVIL_PATTERN}
    )
    started = time.monotonic()
    failure = validate_response_text(validator, json.dumps({"y": "a" * 27 + "!"}))
    assert time.monotonic() - started < 1
    assert failure is not None and "timed out" in str(failure)


@pytest.mark.parametrize(
    "schema",
    [
        {"x-foo": {"p": {"$schema": S2020, "pattern": EVIL_PATTERN}}, "properties": {"y": {"$ref": "#/x-foo/p"}}},
        {"const": {"$schema": S2020, "pattern": EVIL_PATTERN}, "properties": {"y": {"$ref": "#/const"}}},
    ],
)
def test_dialect_anywhere_in_document_is_invalid_schema(schema: dict) -> None:
    with pytest.raises(InvalidResponseSchemaError, match=r"\$schema is allowed only at the schema root"):
        compile_response_schema(schema)


def test_large_valid_answer_fits_the_regex_budget() -> None:
    validator = compile_response_schema(
        {"type": "object", "properties": {"v": {"type": "array", "items": {"type": "string", "pattern": "^[a-z]+$"}}}}
    )
    text = json.dumps({"v": ["abcdefghijklmnopqrstuvwxyzabcd"] * 45000})
    assert len(text) > 1_400_000
    assert validate_response_text(validator, text) is None


def test_oversized_schema_is_invalid_schema() -> None:
    schema = {"type": "object", "description": "x" * rsv.RESPONSE_SCHEMA_MAX_BYTES}
    with pytest.raises(InvalidResponseSchemaError, match="larger than"):
        compile_response_schema(schema)


def test_async_compile_runs_on_dedicated_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    import anyio.to_thread

    limiters: list[object] = []
    real_run_sync = anyio.to_thread.run_sync

    async def tracking_run_sync(func, *args, limiter=None, **kwargs):
        limiters.append(limiter)
        return await real_run_sync(func, *args, limiter=limiter, **kwargs)

    monkeypatch.setattr(anyio.to_thread, "run_sync", tracking_run_sync)
    validator = run_async(rsv.response_validator_for_request_async(_openai_request(SCHEMA)))
    assert validator is not None
    assert limiters == [rsv.RESPONSE_SCHEMA_LIMITER]


@pytest.mark.parametrize(
    "schema",
    [
        # From review: meta-schema reached through a reference hidden in an
        # unknown keyword, then $dynamicRef "#meta" escalates to stdlib re.
        {
            "$id": "urn:root",
            "$dynamicAnchor": "meta",
            "x-foo": {"$ref": S2020},
            "pattern": EVIL_PATTERN,
            "properties": {"y": {"$ref": "#/x-foo"}},
        },
        {"x-foo": {"$ref": "https://schemas.example/zz"}, "properties": {"y": {"$ref": "#/x-foo"}}},
        {"const": {"$ref": S2020}, "properties": {"y": {"$ref": "#/const"}}},
    ],
)
def test_reference_outside_subschemas_is_invalid_schema(schema: dict) -> None:
    with pytest.raises(InvalidResponseSchemaError, match="allowed only inside subschemas"):
        compile_response_schema(schema)


@pytest.mark.parametrize(
    "pattern",
    [
        "a{4294967294}",
        "(?:a{1000}){10000}",
        "a{200000}",
        "a{200000,}",
        # From review: parentheses inside comments must not hide nesting.
        "(?:(?:a{1000}(?#()){1000}(?#()){1000}",
        "(?x)(?:(?:a{1000} # (\n){1000} # (\n){1000}",
        "(?:(?:a{1000}[(]){1000}[(]){1000}",
    ],
)
def test_huge_counted_repeat_is_rejected_before_compiling(monkeypatch: pytest.MonkeyPatch, pattern: str) -> None:
    def forbidden_compile(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("pattern must be rejected before regex.compile")

    monkeypatch.setattr(rsv.regex, "compile", forbidden_compile)
    with pytest.raises(InvalidResponseSchemaError, match="too large once counted repeats are expanded"):
        rsv._check_document({"type": "string", "pattern": pattern})


def test_large_character_class_counts_its_members() -> None:
    # From review: 5000 non-adjacent members copied 50000 times.
    big_class = "".join(chr(0x4E00 + 2 * index) for index in range(5000))
    with pytest.raises(InvalidResponseSchemaError, match="too large once counted repeats are expanded"):
        rsv._check_document({"type": "string", "pattern": f"(?:[{big_class}]){{50000}}"})


@pytest.mark.parametrize(
    "pattern",
    [
        "^[0-9a-f]{1,64}$",
        "^\\d{4}-\\d{2}-\\d{2}$",
        "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
        "^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$",
    ],
)
def test_typical_patterns_are_accepted(pattern: str) -> None:
    compile_response_schema({"type": "string", "pattern": pattern})


def test_upper_bound_of_repeat_is_not_counted() -> None:
    # regex unrolls only the lower bound: a{0,10000000} compiles to ~13 MB.
    assert rsv._estimate_expanded_size("a{0,10000000}") == 1
    assert rsv._estimate_expanded_size("(?:(?:a{0,1000}){0,1000}){0,1000}") == 1
    assert rsv._estimate_expanded_size("a{1000,2000}") == 1000


def test_pattern_outside_stdlib_syntax_is_invalid_schema() -> None:
    with pytest.raises(InvalidResponseSchemaError, match="invalid regular expression"):
        rsv._check_document({"type": "string", "pattern": "\\p{L}+"})


def test_many_long_optional_repeats_are_accepted() -> None:
    properties = {f"field{i}": {"type": "string", "pattern": "^.{0,4096}$"} for i in range(30)}
    validator = compile_response_schema({"type": "object", "properties": properties})
    assert validate_response_text(validator, '{"field0": "ok"}') is None


def test_root_draft_2020_12_dialect_is_accepted() -> None:
    validator = compile_response_schema({"$schema": "https://json-schema.org/draft/2020-12/schema", **SCHEMA})
    assert validate_response_text(validator, '{"city": "Paris", "temp": 1}') is None


def test_regex_budget_is_shared_by_the_whole_check(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    # Each value backtracks for tens of milliseconds, well under the per-match
    # timeout; together they would run for over a second.
    monkeypatch.setattr(rsv, "RESPONSE_SCHEMA_REGEX_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(rsv, "RESPONSE_SCHEMA_REGEX_BUDGET_SECONDS", 0.3)
    validator = compile_response_schema(
        {"type": "object", "properties": {"v": {"type": "array", "items": {"pattern": "^(a|aa)+$"}}}}
    )
    started = time.monotonic()
    failure = validate_response_text(validator, json.dumps({"v": ["a" * 26 + "!"] * 30}))
    elapsed = time.monotonic() - started
    assert failure is not None and failure.behavior_class == "schema_mismatch"
    assert "timed out" in str(failure)
    assert elapsed < 0.7


def test_too_deep_schema_is_invalid_schema() -> None:
    schema: dict = {}
    node = schema
    for _ in range(5000):
        node["items"] = {}
        node = node["items"]
    with pytest.raises(InvalidResponseSchemaError, match="nested too deeply"):
        compile_response_schema(schema)


def test_too_deep_answer_is_schema_mismatch() -> None:
    validator = compile_response_schema(
        {
            "$defs": {"nested": {"type": "array", "items": {"$ref": "#/$defs/nested"}}},
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/nested"}},
        }
    )
    failure = validate_response_text(validator, '{"a": ' + "[" * 900 + "]" * 900 + "}")
    assert failure is not None and failure.behavior_class == "schema_mismatch"
    assert "nested too deeply" in str(failure)


def test_buffer_stream_anthropic_message_stop_is_terminal() -> None:
    chunks = [
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"{}"}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]

    async def scenario() -> tuple[bool, bool]:
        *_rest, with_stop = await buffer_stream_for_validation(
            _stream(chunks), is_anthropic_provider=True, max_buffered_bytes=4096
        )
        *_rest, without_stop = await buffer_stream_for_validation(
            _stream(chunks[:1]), is_anthropic_provider=True, max_buffered_bytes=4096
        )
        return with_stop, without_stop

    assert run_async(scenario()) == (True, False)


def test_unresolvable_during_validation_is_invalid_schema() -> None:
    from referencing.exceptions import Unresolvable

    class _BrokenValidator:
        def iter_errors(self, _instance: object):
            raise Unresolvable(ref="#/nowhere")

    with pytest.raises(InvalidResponseSchemaError):
        validate_response_text(rsv.CompiledResponseSchema(_BrokenValidator(), {}, 0), '{"a": 1}')


def test_extract_text_openai_anthropic_and_tool_calls() -> None:
    openai = {"choices": [{"finish_reason": "stop", "message": {"content": '{"a": 1}'}}]}
    assert extract_non_stream_response_text(openai, is_anthropic_provider=False) == '{"a": 1}'
    anthropic = {"stop_reason": "end_turn", "content": [{"type": "text", "text": '{"a": 1}'}]}
    assert extract_non_stream_response_text(anthropic, is_anthropic_provider=True) == '{"a": 1}'
    tool_call = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {"content": None, "tool_calls": [{"id": "c", "type": "function"}]},
            }
        ]
    }
    assert extract_non_stream_response_text(tool_call, is_anthropic_provider=False) is None
    anthropic_tool = {"stop_reason": "tool_use", "content": [{"type": "tool_use", "name": "f"}]}
    assert extract_non_stream_response_text(anthropic_tool, is_anthropic_provider=True) is None
    refusal = {"choices": [{"finish_reason": "stop", "message": {"content": None, "refusal": "no"}}]}
    # A refusal is not exempt: its empty content fails the check.
    assert extract_non_stream_response_text(refusal, is_anthropic_provider=False) == ""


def _stream(chunks: list[bytes]) -> StreamingResponse:
    async def body() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    return StreamingResponse(body(), media_type="text/event-stream")


async def _read(response: StreamingResponse) -> bytes:
    return b"".join([chunk async for chunk in response.body_iterator])


def test_buffer_stream_collects_text_and_replays_bytes() -> None:
    chunks = [
        b'data: {"choices":[{"index":0,"delta":{"content":"{\\"city\\": "}}]}\n\n',
        b'data: {"choices":[{"index":0,"delta":{"content":"\\"Paris\\"}"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    async def scenario() -> None:
        response, text, error, _saw_done = await buffer_stream_for_validation(
            _stream(chunks), is_anthropic_provider=False, max_buffered_bytes=1024
        )
        assert error is None
        assert text == '{"city": "Paris"}'
        assert await _read(response) == b"".join(chunks)

    run_async(scenario())


def test_buffer_stream_tool_call_is_not_subject_to_schema() -> None:
    chunks = [
        b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f"}}]}}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    async def scenario() -> None:
        _response, text, error, _saw_done = await buffer_stream_for_validation(
            _stream(chunks), is_anthropic_provider=False, max_buffered_bytes=1024
        )
        assert error is None and text is None

    run_async(scenario())


def test_buffer_stream_anthropic_text() -> None:
    chunks = [
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"{}"}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]

    async def scenario() -> None:
        _response, text, error, _saw_done = await buffer_stream_for_validation(
            _stream(chunks), is_anthropic_provider=True, max_buffered_bytes=1024
        )
        assert error is None and text == "{}"

    run_async(scenario())


def test_buffer_stream_overflow_is_stream_probe_overflow() -> None:
    chunks = [b'data: {"choices":[{"index":0,"delta":{"content":"' + b"x" * 200 + b'"}}]}\n\n'] * 3

    async def scenario() -> None:
        _response, text, error, _saw_done = await buffer_stream_for_validation(
            _stream(chunks), is_anthropic_provider=False, max_buffered_bytes=300
        )
        assert text is None
        assert error is not None and error.behavior_class == "stream_probe_overflow"

    run_async(scenario())
