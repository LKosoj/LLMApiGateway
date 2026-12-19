import json

from fastapi.responses import StreamingResponse

from llm_gateway_core.chat.dispatch import _finalize_chat_success_response
from llm_gateway_core.chat.responses_upstream import (
    responses_response_to_chat,
    responses_stream_to_chat,
)
from llm_gateway_core.chat.sanitizers import (
    StreamCitationFilter,
    resolve_text_citations,
    strip_pua_citation_markers,
)
from tests._async_compat import run_async


def _sse_event(kind: str, data: dict) -> bytes:
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


async def _collect_stream_bytes(response: StreamingResponse) -> bytes:
    out = b""
    async for chunk in response.body_iterator:
        out += chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")
    return out


def _collect_openai_stream_content(raw_bytes: bytes) -> tuple[str, list[dict]]:
    chunks = [
        json.loads(line[6:])
        for line in raw_bytes.decode("utf-8").splitlines()
        if line.startswith("data: {")
    ]
    text_parts: list[str] = []
    for chunk in chunks:
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                text_parts.append(delta["content"])
    return "".join(text_parts), chunks


def test_resolve_text_citations_materializes_shared_span_escapes_brackets_and_falls_back_to_hostname():
    marker = "\ue200cite\ue202turn272258search1\ue202turn272258search4\ue201"
    text = f"Release notes {marker}."
    start = text.index(marker)
    end = start + len(marker)

    resolved = resolve_text_citations(
        text,
        [
            {
                "type": "url_citation",
                "url": "https://openai.com/news/release",
                "title": "OpenAI [2026]",
                "start_index": start,
                "end_index": end,
            },
            {
                "type": "url_citation",
                "url": "https://docs.example.org/guide",
                "title": "   ",
                "start_index": start,
                "end_index": end,
            },
            {
                "type": "url_citation",
                "url": "javascript:alert(1)",
                "title": "Bad",
                "start_index": start,
                "end_index": end,
            },
        ],
    )

    assert "citeturn" not in resolved
    assert "\ue200" not in resolved and "\ue201" not in resolved
    assert "javascript:" not in resolved
    assert resolved == (
        "Release notes [OpenAI [2026\\]](https://openai.com/news/release) "
        "[docs.example.org](https://docs.example.org/guide)."
    )


def test_resolve_text_citations_deduplicates_adjacent_urls_and_handles_overlapping_or_invalid_spans():
    m1 = "\ue200cite\ue202turn1search0\ue201"
    m2 = "\ue200cite\ue202turn1search1\ue201"
    text = f"Fact {m1} {m2}."
    s1 = text.index(m1)
    e1 = s1 + len(m1)
    s2 = text.index(m2)
    e2 = s2 + len(m2)

    resolved = resolve_text_citations(
        text,
        [
            {"type": "url_citation", "url": "https://example.com/a", "title": "A", "start_index": s1, "end_index": e1},
            # Adjacent duplicate URL should not produce a second identical link.
            {"type": "url_citation", "url": "https://example.com/a", "title": "A", "start_index": s2, "end_index": e2},
            # Overlapping span must not corrupt text; its URL falls back to Sources.
            {
                "type": "url_citation",
                "url": "https://example.com/overlap",
                "title": "Overlap",
                "start_index": s1 + 1,
                "end_index": e1 + 2,
            },
            # Out-of-bounds span must not raise; its URL falls back to Sources.
            {
                "type": "url_citation",
                "url": "https://example.com/oob",
                "title": "OOB",
                "start_index": 999,
                "end_index": 1005,
            },
        ],
    )

    assert "citeturn" not in resolved
    assert resolved.count("https://example.com/a") == 1
    assert "[A](https://example.com/a)" in resolved
    assert "\n\nSources:\n" in resolved
    assert "- [Overlap](https://example.com/overlap)" in resolved
    assert "- [OOB](https://example.com/oob)" in resolved


def test_strip_pua_citation_markers_strips_blocks_unclosed_tail_and_stray_chars():
    raw = "A \ue200cite\ue202turn1search0\ue201 B \ue205 C \ue200cite\ue202turn9search2"
    cleaned = strip_pua_citation_markers(raw)
    assert cleaned == "A  B  C "
    assert "citeturn" not in cleaned


def test_responses_non_stream_materializes_url_citations_and_strips_pua():
    marker = "\ue200cite\ue202turn272258search1\ue202turn272258search4\ue201"
    raw_text = f"Summary {marker}."
    start = raw_text.index(marker)
    end = start + len(marker)

    result = responses_response_to_chat(
        {
            "id": "resp-cite-1",
            "model": "gpt-5",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": raw_text,
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://example.com/one",
                                    "title": "Source One",
                                    "start_index": start,
                                    "end_index": end,
                                },
                                {
                                    "type": "url_citation",
                                    "url": "https://example.com/two",
                                    "title": "Source Two",
                                    "start_index": start,
                                    "end_index": end,
                                },
                            ],
                        }
                    ],
                }
            ],
        }
    )

    content = result["choices"][0]["message"]["content"]
    assert "citeturn" not in content
    assert content == "Summary [Source One](https://example.com/one) [Source Two](https://example.com/two)."


def test_responses_stream_strips_chunk_split_pua_and_emits_collected_citations_before_finish():
    events = [
        _sse_event(
            "response.created",
            {"type": "response.created", "response": {"id": "resp-s1", "model": "gpt-5", "created_at": 1}},
        ),
        _sse_event("response.output_text.delta", {"type": "response.output_text.delta", "delta": "Answer \ue200ci"}),
        _sse_event(
            "response.output_text.delta",
            {"type": "response.output_text.delta", "delta": "te\ue202turn272258search1\ue202turn272258"},
        ),
        _sse_event("response.output_text.delta", {"type": "response.output_text.delta", "delta": "search4\ue201."}),
        _sse_event(
            "response.output_text.annotation.added",
            {
                "type": "response.output_text.annotation.added",
                "annotation": {
                    "type": "url_citation",
                    "url": "https://example.com/one",
                    "title": "Source One",
                    "start_index": 7,
                    "end_index": 49,
                },
            },
        ),
        _sse_event(
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp-s1",
                    "model": "gpt-5",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Answer \ue200cite\ue202turn272258search1\ue202turn272258search4\ue201.",
                                    "annotations": [
                                        {
                                            "type": "url_citation",
                                            "url": "https://example.com/one",
                                            "title": "Source One",
                                        },
                                        {
                                            "type": "url_citation",
                                            "url": "https://example.com/two",
                                            "title": "Source Two",
                                        },
                                    ],
                                }
                            ],
                        }
                    ],
                },
            },
        ),
    ]

    async def source():
        for event in events:
            yield event

    async def scenario():
        converted = responses_stream_to_chat(StreamingResponse(source(), media_type="text/event-stream"), "gpt-5")
        raw = await _collect_stream_bytes(converted)
        assert raw.count(b"data: [DONE]") == 1
        content, chunks = _collect_openai_stream_content(raw)
        assert "citeturn" not in content
        assert "\ue200" not in content and "\ue201" not in content
        assert "[Source One](https://example.com/one)" in content
        assert "[Source Two](https://example.com/two)" in content
        assert content.count("https://example.com/one") == 1
        # Sources chunk must arrive before the finish_reason chunk.
        finish_idx = next(
            idx for idx, chunk in enumerate(chunks) if chunk["choices"][0].get("finish_reason") == "stop"
        )
        sources_idx = next(
            idx
            for idx, chunk in enumerate(chunks)
            if "Sources:" in (chunk["choices"][0].get("delta", {}).get("content") or "")
        )
        assert sources_idx < finish_idx

    run_async(scenario())


def test_chat_completions_non_stream_resolves_nested_annotations_top_level_citations_and_orphans():
    marker = "\ue200cite\ue202turn272258search1\ue201"
    raw_content = f"Result {marker}."
    start = raw_content.index(marker)
    end = start + len(marker)

    with_annotations = {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": raw_content,
                    "annotations": [
                        {
                            "type": "url_citation",
                            "url_citation": {
                                "url": "https://example.com/nested",
                                "title": "Nested Source",
                                "start_index": start,
                                "end_index": end,
                            },
                        }
                    ],
                },
            }
        ],
        "citations": ["https://example.com/nested", "https://example.com/extra"],
    }

    finalized = _finalize_chat_success_response(with_annotations, "gpt-5", {"model": "gpt-5"})
    content = finalized["choices"][0]["message"]["content"]
    assert "citeturn" not in content
    assert "[Nested Source](https://example.com/nested)" in content
    assert content.count("https://example.com/nested") == 1
    assert "- [example.com](https://example.com/extra)" in content

    orphan = {
        "id": "chatcmpl-2",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Orphan \ue200cite\ue202turn272258search1\ue202turn272258search4\ue201 text.",
                },
            }
        ],
    }
    finalized_orphan = _finalize_chat_success_response(orphan, "gpt-5", {"model": "gpt-5"})
    orphan_content = finalized_orphan["choices"][0]["message"]["content"]
    assert orphan_content == "Orphan  text."
    assert "citeturn" not in orphan_content


def test_chat_completions_stream_handles_chunk_split_pua_annotations_and_orphans():
    stream_chunks_with_annotations = [
        {"id": "c1", "model": "gpt-5", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello \ue200ci"}}]},
        {
            "id": "c1",
            "model": "gpt-5",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "content": "te\ue202turn272258search1\ue201 world",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "url": "https://example.com/stream",
                                    "title": "Stream Ref",
                                },
                            }
                        ],
                    },
                }
            ],
        },
        {"id": "c1", "model": "gpt-5", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]

    async def source_with_annotations():
        for chunk in stream_chunks_with_annotations:
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    stream_chunks_orphan = [
        {"id": "c2", "model": "gpt-5", "choices": [{"index": 0, "delta": {"content": "Clean \ue200cite\ue202turn1"}}]},
        {"id": "c2", "model": "gpt-5", "choices": [{"index": 0, "delta": {"content": "search9\ue201 end"}}]},
        {"id": "c2", "model": "gpt-5", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]

    async def source_orphan():
        for chunk in stream_chunks_orphan:
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    async def scenario():
        resp1 = _finalize_chat_success_response(
            StreamingResponse(source_with_annotations(), media_type="text/event-stream"),
            "gpt-5",
            {"model": "gpt-5", "stream": True},
        )
        raw1 = await _collect_stream_bytes(resp1)
        content1, _ = _collect_openai_stream_content(raw1)
        assert "citeturn" not in content1
        assert "Hello  world" in content1
        assert "Sources:\n- [Stream Ref](https://example.com/stream)" in content1

        resp2 = _finalize_chat_success_response(
            StreamingResponse(source_orphan(), media_type="text/event-stream"),
            "gpt-5",
            {"model": "gpt-5", "stream": True},
        )
        raw2 = await _collect_stream_bytes(resp2)
        content2, _ = _collect_openai_stream_content(raw2)
        assert content2 == "Clean  end"
        assert "citeturn" not in content2
        assert "Sources:" not in content2

    run_async(scenario())


def test_stream_citation_filter_skips_url_already_present_in_text_and_drops_unclosed_pua():
    flt = StreamCitationFilter()
    out = flt.feed_text("See [Example](https://example.com/already) ")
    out += flt.feed_text("\ue200cite\ue202turn1search0")
    flt.add_annotations(
        [
            {"type": "url_citation", "url": "https://example.com/already", "title": "Example"},
            {"type": "url_citation", "url": "https://example.com/new", "title": "New Ref"},
        ]
    )
    tail = flt.flush()
    full = out + tail
    assert "citeturn" not in full
    assert full.count("https://example.com/already") == 1
    assert "- [New Ref](https://example.com/new)" in full


def test_strip_pua_citation_markers_strips_bare_citeturn_tokens_and_preserves_prose():
    bare = (
        "В приложении карта тем. "
        "citeturn699132view3turn699132view2turn699132view1turn699132view0turn699132view4"
    )
    assert strip_pua_citation_markers(bare).strip() == "В приложении карта тем."
    assert resolve_text_citations(bare).strip() == "В приложении карта тем."
    assert strip_pua_citation_markers("Please cite turn 3.") == "Please cite turn 3."


def test_non_stream_tool_calls_arguments_strip_pua_escaped_and_bare_citations():
    response_data = {
        "id": "chatcmpl-tc-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "agent_tools.deliver_to_user",
                                "arguments": json.dumps(
                                    {
                                        "text": (
                                            "Готово. "
                                            "\ue200cite\ue202turn699132view3\ue202turn699132view2\ue201"
                                        ),
                                        "notes": "См. citeturn699132view1turn699132view0",
                                    },
                                    ensure_ascii=True,
                                ),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    result = _finalize_chat_success_response(response_data, "gpt-5", {"model": "gpt-5", "stream": False})
    parsed_args = json.loads(result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert parsed_args["text"].strip() == "Готово."
    assert parsed_args["notes"].strip() == "См."

    responses_payload = {
        "id": "resp-tc-1",
        "status": "completed",
        "model": "gpt-5",
        "output": [
            {
                "type": "function_call",
                "call_id": "call_2",
                "name": "agent_tools.deliver_to_user",
                "arguments": (
                    '{"text": "Отчёт. '
                    '\ue200cite\ue202turn699132view3\ue201 '
                    'citeturn699132view4"}'
                ),
            }
        ],
    }
    chat_result = responses_response_to_chat(responses_payload)
    parsed_resp_args = json.loads(chat_result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert parsed_resp_args["text"].strip() == "Отчёт."


def test_stream_tool_calls_arguments_strip_split_pua_and_escaped_pua_citations():
    responses_events = [
        _sse_event("response.created", {"type": "response.created", "response": {"id": "resp-tc-s1", "model": "gpt-5"}}),
        _sse_event(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "call_s1", "name": "deliver_to_user", "arguments": ""},
            },
        ),
        _sse_event(
            "response.function_call_arguments.delta",
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"text": "Готово. \\u'},
        ),
        _sse_event(
            "response.function_call_arguments.delta",
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": 'e200cite\\ue202turn699132view3\\ue2'},
        ),
        _sse_event(
            "response.function_call_arguments.delta",
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '01"}'},
        ),
        _sse_event(
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp-tc-s1",
                    "status": "completed",
                    "model": "gpt-5",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call_s1",
                            "name": "deliver_to_user",
                            "arguments": '{"text": "Готово."}',
                        }
                    ],
                },
            },
        ),
    ]

    async def responses_source():
        for ev in responses_events:
            yield ev

    openai_stream_chunks = [
        {
            "id": "c-tc-1",
            "model": "gpt-5",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_o1",
                                "type": "function",
                                "function": {"name": "deliver_to_user", "arguments": '{"text": "Ответ. \ue200ci'},
                            }
                        ],
                    },
                }
            ],
        },
        {
            "id": "c-tc-1",
            "model": "gpt-5",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": 'te\ue202turn699132view3\ue201"}'}}
                        ]
                    },
                }
            ],
        },
        {"id": "c-tc-1", "model": "gpt-5", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]

    async def openai_source():
        for chunk in openai_stream_chunks:
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    def collect_tool_args(raw_sse: bytes) -> str:
        parts: list[str] = []
        for block in raw_sse.decode("utf-8").split("\n\n"):
            if not block.startswith("data: "):
                continue
            payload = block[6:].strip()
            if payload == "[DONE]":
                continue
            data = json.loads(payload)
            for choice in data.get("choices") or []:
                for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                    arg = (tc.get("function") or {}).get("arguments")
                    if isinstance(arg, str):
                        parts.append(arg)
        return "".join(parts)

    async def scenario():
        converted = responses_stream_to_chat(
            StreamingResponse(responses_source(), media_type="text/event-stream"),
            "gpt-5",
        )
        raw1 = await _collect_stream_bytes(converted)
        args1 = json.loads(collect_tool_args(raw1))
        assert args1["text"].strip() == "Готово."

        sanitized = _finalize_chat_success_response(
            StreamingResponse(openai_source(), media_type="text/event-stream"),
            "gpt-5",
            {"model": "gpt-5", "stream": True},
        )
        raw2 = await _collect_stream_bytes(sanitized)
        args2 = json.loads(collect_tool_args(raw2))
        assert args2["text"].strip() == "Ответ."

    run_async(scenario())
