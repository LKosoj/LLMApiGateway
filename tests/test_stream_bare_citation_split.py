import json
import time

from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.dispatch import _finalize_chat_success_response
from llm_gateway_core.chat.sanitizers import (
    StreamCitationFilter,
    StreamToolArgumentsCitationFilter,
    sanitize_tool_call_arguments,
    strip_pua_citation_markers,
)
from tests._async_compat import run_async

_BARE_CITATION_SPLIT_CASES = [
    "see citeturn699132view3 now",
    "a citeturn1search2turn3view4 b",
    "citeturn1view2",
    "cited citeable city c ci cit cite",
    "foociteturn1view2 x",
    "x \ue200cite\ue202turn0search1\ue201 y citeturn5news6",
    "plain text, nothing here",
    "line\nciteturn1view2 x",
    "tab\tciteturn1view2\tend",
    'q "citeturn1view2" e',
    "back\\citeturn1view2 x",
    "back\\nciteturn1view2 x",
    "éciteturn1view2 é",
]

_RAW_JSON_ESCAPE_CASES = [
    '{"q": "\\u0041citeturn1view2 x"}',
    '{"q": "citeturn1view2\\u0041 x"}',
    '{"q": "\\u0020citeturn1view2\\u0020"}',
]

_JSON_STRUCTURE_CASES = [
    '{"citeturn1view2": "a citeturn1view2 b"}',
    '{"a\\"citeturn1view2": ["citeturn1view2", {"citeturn5news6": "x citeturn5news6"}], "k": [1, "cite"]}',
    '{"q": "\\ue200cite\\" x\\ue201 y", "\\ue200citeturn1view2\\ue201": 1}',
    '{"\ue200cite\ue202turn1\ue201k": "\ue200cite\ue202turn1\ue201v"}',
    '["citeturn1view2", "ok"]',
    '"citeturn1view2 x"',
]


def test_stream_tool_arguments_filter_matches_non_stream_for_every_two_chunk_split():
    cases = [json.dumps({"q": text, "n": 1}, ensure_ascii=False) for text in _BARE_CITATION_SPLIT_CASES]
    cases += [json.dumps({"q": text}, ensure_ascii=True) for text in _BARE_CITATION_SPLIT_CASES]
    cases += _RAW_JSON_ESCAPE_CASES + _JSON_STRUCTURE_CASES
    for arguments in cases:
        expected = json.loads(sanitize_tool_call_arguments(arguments))
        for cut in range(len(arguments) + 1):
            flt = StreamToolArgumentsCitationFilter()
            out = flt.feed(arguments[:cut]) + flt.feed(arguments[cut:]) + flt.flush()
            assert json.loads(out) == expected, (arguments[:cut], arguments[cut:])


def test_stream_tool_arguments_filter_strips_bare_citeturn_after_json_escape():
    flt = StreamToolArgumentsCitationFilter()
    out = flt.feed('{"q": "line\\nciteturn1view2 x"}') + flt.flush()
    assert json.loads(out) == {"q": "line\n x"}


def test_stream_tool_arguments_filter_keeps_object_keys_unchanged():
    flt = StreamToolArgumentsCitationFilter()
    out = flt.feed('{"citeturn1view2": "a citeturn1view2 b"}') + flt.flush()
    assert json.loads(out) == {"citeturn1view2": "a  b"}


def test_stream_filters_hold_long_words_in_linear_time():
    word = "A" * 200_000
    started = time.monotonic()
    text_filter = StreamCitationFilter()
    assert text_filter.feed_text(word + " x") + text_filter.flush() == word + " x"
    args_filter = StreamToolArgumentsCitationFilter()
    arguments = json.dumps({"q": word + " x"})
    assert args_filter.feed(arguments) + args_filter.flush() == arguments
    assert time.monotonic() - started < 2


def test_stream_citation_filter_matches_non_stream_for_every_two_chunk_split():
    for text in _BARE_CITATION_SPLIT_CASES:
        expected = strip_pua_citation_markers(text)
        for cut in range(len(text) + 1):
            flt = StreamCitationFilter()
            out = flt.feed_text(text[:cut]) + flt.feed_text(text[cut:]) + flt.flush()
            assert out == expected, (text[:cut], text[cut:])


def test_chat_completions_stream_strips_chunk_split_bare_citeturn_and_releases_held_tail():
    stream_chunks = [
        {"id": "c2", "model": "gpt-5", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Итог: cite"}}]},
        {"id": "c2", "model": "gpt-5", "choices": [{"index": 0, "delta": {"content": "turn1view2 готово ci"}}]},
        {"id": "c2", "model": "gpt-5", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]

    async def source():
        for chunk in stream_chunks:
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def scenario():
        resp = _finalize_chat_success_response(
            StreamingResponse(source(), media_type="text/event-stream"),
            "gpt-5",
            {"model": "gpt-5", "stream": True},
        )
        raw = b""
        async for chunk in resp.body_iterator:
            raw += chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")
        content_parts: list[str] = []
        for line in raw.decode("utf-8").splitlines():
            if not line.startswith("data: {"):
                continue
            for choice in json.loads(line[6:]).get("choices") or []:
                delta = choice.get("delta")
                if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                    content_parts.append(delta["content"])
        assert "".join(content_parts) == "Итог:  готово ci"

    run_async(scenario())
