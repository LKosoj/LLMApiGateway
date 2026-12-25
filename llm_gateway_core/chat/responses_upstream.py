"""Translate a model's Responses upstream into the gateway's chat format."""

import copy
import json
import time
from uuid import uuid4

import httpx
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from ..services.request_handler import replace_streaming_response_body
from ..services.stream_observation import STREAM_EVENT_MAX_BYTES, SSEEventTooLarge, SSEFramer, parse_sse_json
from .sanitizers import (
    StreamCitationFilter,
    StreamToolArgumentsCitationFilter,
    resolve_text_citations,
    sanitize_tool_call_arguments,
)


def chat_request_to_responses(payload: dict) -> dict:
    result = dict(payload)
    items = []
    for message in result.pop("messages", []):
        role = message["role"]
        content = message.get("content")
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": content or ""})
            continue
        if content is not None:
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part["type"] == "text":
                        parts.append(
                            {"type": "output_text" if role == "assistant" else "input_text", "text": part["text"]}
                        )
                    elif part["type"] == "image_url":
                        image = part["image_url"]
                        image_part = {
                            "type": "input_image",
                            "image_url": image if isinstance(image, str) else image["url"],
                        }
                        if isinstance(image, dict) and "detail" in image:
                            image_part["detail"] = image["detail"]
                        parts.append(image_part)
                    elif part["type"] == "refusal":
                        parts.append(copy.deepcopy(part))
                    else:
                        raise HTTPException(400, f"Responses upstream does not support content type '{part['type']}'.")
                content = parts
            items.append({"role": role, "content": content})
        for call in message.get("tool_calls", []):
            if call.get("type", "function") != "function":
                raise HTTPException(400, "Responses upstream supports function tool calls only.")
            items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
    result["input"] = items
    if "max_completion_tokens" in result:
        result["max_output_tokens"] = result.pop("max_completion_tokens")
        result.pop("max_tokens", None)
    elif "max_tokens" in result:
        result["max_output_tokens"] = result.pop("max_tokens")
    result.pop("stream_options", None)
    result.pop("frequency_penalty", None)
    result.pop("presence_penalty", None)
    if "n" in result and result.pop("n") != 1:
        raise HTTPException(400, "Responses upstream supports n=1 only.")
    for field in (
        "stop",
        "logprobs",
        "top_logprobs",
        "logit_bias",
        "seed",
        "audio",
        "modalities",
        "prediction",
        "web_search_options",
        "functions",
        "function_call",
    ):
        if field in result:
            raise HTTPException(400, f"Responses upstream does not support '{field}'.")
    if "reasoning_effort" in result:
        result["reasoning"] = {**result.get("reasoning", {}), "effort": result.pop("reasoning_effort")}
    if "verbosity" in result:
        result["text"] = {**result.get("text", {}), "verbosity": result.pop("verbosity")}
    if "response_format" in result:
        fmt = result.pop("response_format")
        if fmt.get("type") == "json_schema":
            fmt = {"type": "json_schema", **fmt["json_schema"]} if "json_schema" in fmt else fmt
        result["text"] = {**result.get("text", {}), "format": fmt}
    if "tools" in result:
        tools = []
        for tool in result["tools"]:
            if tool.get("type") != "function":
                raise HTTPException(400, "Responses upstream supports function tools only.")
            tools.append({"type": "function", "strict": False, **tool["function"]})
        result["tools"] = tools
    choice = result.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") == "function":
        if "function" in choice:
            result["tool_choice"] = {"type": "function", "name": choice["function"]["name"]}
    return result


def responses_usage_to_chat(usage: dict) -> dict:
    result = {
        key: value
        for key, value in usage.items()
        if key
        not in {
            "input_tokens",
            "output_tokens",
            "input_tokens_details",
            "output_tokens_details",
        }
    }
    result["prompt_tokens"] = usage.get("input_tokens", 0)
    result["completion_tokens"] = usage.get("output_tokens", 0)
    result["total_tokens"] = usage.get("total_tokens", result["prompt_tokens"] + result["completion_tokens"])
    if isinstance(usage.get("input_tokens_details"), dict):
        result["prompt_tokens_details"] = copy.deepcopy(usage["input_tokens_details"])
    if isinstance(usage.get("output_tokens_details"), dict):
        result["completion_tokens_details"] = copy.deepcopy(usage["output_tokens_details"])
    return result


def responses_response_to_chat(payload: dict) -> dict:
    if payload.get("error"):
        return {"error": payload["error"]}
    if payload.get("status") not in {"completed", "incomplete"}:
        return {"error": {"message": "Responses upstream did not complete the response."}}
    incomplete_error = {"error": {"message": "Responses upstream returned incomplete output."}}
    message = {"role": "assistant", "content": ""}
    tools = []
    output = payload.get("output")
    if not isinstance(output, list):
        return incomplete_error
    for item in output:
        if not isinstance(item, dict):
            return incomplete_error
        if item.get("type") == "message":
            content = item.get("content")
            if not isinstance(content, list):
                return incomplete_error
            for part in content:
                if not isinstance(part, dict):
                    return incomplete_error
                if part.get("type") == "output_text":
                    if not isinstance(part.get("text"), str):
                        return incomplete_error
                    message["content"] += resolve_text_citations(part["text"], part.get("annotations"))
                elif part.get("type") == "refusal":
                    if not isinstance(part.get("refusal"), str):
                        return incomplete_error
                    message["refusal"] = message.get("refusal", "") + part["refusal"]
        elif item.get("type") == "function_call":
            if any(not isinstance(item.get(key), str) or not item[key] for key in ("call_id", "name", "arguments")):
                return incomplete_error
            tools.append(
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {
                        "name": item["name"],
                        "arguments": sanitize_tool_call_arguments(item["arguments"]),
                    },
                }
            )
        elif item.get("type") == "reasoning":
            parts = item.get("summary", [])
            if not isinstance(parts, list) or any(not isinstance(part, dict) for part in parts):
                return incomplete_error
            if any(not isinstance(part.get("text", ""), str) for part in parts):
                return incomplete_error
            summary = "".join(part.get("text", "") for part in parts)
            if summary:
                message["reasoning_content"] = message.get("reasoning_content", "") + summary
    if tools:
        message["tool_calls"] = tools
        if not message["content"]:
            message["content"] = None
    reason = "tool_calls" if tools else "stop"
    if payload.get("status") == "incomplete":
        detail = (payload.get("incomplete_details") or {}).get("reason")
        reason = "length" if detail == "max_output_tokens" else "content_filter"
    result = {
        "id": payload.get("id", ""),
        "object": "chat.completion",
        "created": payload.get("created_at", int(time.time())),
        "model": payload.get("model", ""),
        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
    }
    if isinstance(payload.get("usage"), dict):
        result["usage"] = responses_usage_to_chat(payload["usage"])
    return result


def responses_stream_to_chat(
    response: StreamingResponse, model: str, *, max_event_bytes: int = STREAM_EVENT_MAX_BYTES,
) -> StreamingResponse:
    source = response.body_iterator

    async def generate():
        framer = SSEFramer(max_event_bytes=max_event_bytes)
        metadata = {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
        }
        tools = {}
        tool_arg_filters: dict[int, StreamToolArgumentsCitationFilter] = {}
        citation_filter = StreamCitationFilter()
        completed = False

        def collect_response_annotations(response_obj: dict) -> None:
            output = response_obj.get("output")
            if not isinstance(output, list):
                return
            for out_item in output:
                if not isinstance(out_item, dict) or out_item.get("type") != "message":
                    continue
                content_parts = out_item.get("content")
                if not isinstance(content_parts, list):
                    continue
                for part in content_parts:
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        citation_filter.add_annotations(part.get("annotations"))

        def wrap(delta: dict, *, finish_reason=None, usage=None) -> bytes:
            chunk = {**metadata, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
            if usage is not None:
                chunk["usage"] = usage
            return ("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode()

        def convert(event):
            nonlocal completed
            if completed or event.done:
                return []
            data = parse_sse_json(event)
            if not isinstance(data, dict):
                return []
            kind = data.get("type", event.event)
            if kind == "response.created":
                info = data.get("response")
                if isinstance(info, dict):
                    metadata.update(
                        id=info.get("id") or metadata["id"],
                        created=info.get("created_at", metadata["created"]),
                        model=info.get("model", model),
                    )
                return [wrap({"role": "assistant", "content": ""})]
            if kind == "response.output_text.delta":
                delta_value = data.get("delta")
                if delta_value is None:
                    return []
                if isinstance(delta_value, str):
                    filtered = citation_filter.feed_text(delta_value)
                    if not filtered:
                        return []
                    return [wrap({"content": filtered})]
                return [wrap({"content": delta_value})]
            if kind == "response.output_text.annotation.added":
                annotation = data.get("annotation")
                if isinstance(annotation, dict):
                    citation_filter.add_annotations([annotation])
                return []
            if kind == "response.output_text.done":
                citation_filter.add_annotations(data.get("annotations"))
                return []
            if kind == "response.content_part.done":
                part = data.get("part")
                if isinstance(part, dict) and part.get("type") == "output_text":
                    citation_filter.add_annotations(part.get("annotations"))
                return []
            if kind in {
                "response.refusal.delta",
                "response.reasoning_summary_text.delta",
            }:
                delta_value = data.get("delta")
                if delta_value is None:
                    return []
                key = {
                    "response.refusal.delta": "refusal",
                    "response.reasoning_summary_text.delta": "reasoning_content",
                }[kind]
                return [wrap({key: delta_value})]
            item = data.get("item")
            if kind == "response.output_item.added" and isinstance(item, dict) and item.get("type") == "function_call":
                output_index = data.get("output_index")
                if output_index is None:
                    return []
                index = len(tools)
                tools[output_index] = index
                arg_filter = StreamToolArgumentsCitationFilter()
                tool_arg_filters[output_index] = arg_filter
                raw_args = item.get("arguments", "")
                filtered_args = arg_filter.feed(raw_args) if isinstance(raw_args, str) else raw_args
                return [
                    wrap(
                        {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "id": item.get("call_id", ""),
                                    "type": "function",
                                    "function": {"name": item.get("name", ""), "arguments": filtered_args},
                                }
                            ]
                        }
                    )
                ]
            if kind == "response.function_call_arguments.delta":
                output_index = data.get("output_index")
                delta_value = data.get("delta")
                if output_index not in tools or delta_value is None:
                    return []
                if isinstance(delta_value, str):
                    arg_filter = tool_arg_filters.get(output_index)
                    if arg_filter is not None:
                        delta_value = arg_filter.feed(delta_value)
                        if not delta_value:
                            return []
                return [
                    wrap(
                        {
                            "tool_calls": [
                                {"index": tools[output_index], "function": {"arguments": delta_value}}
                            ]
                        }
                    )
                ]
            if kind == "response.function_call_arguments.done":
                output_index = data.get("output_index")
                arg_filter = tool_arg_filters.get(output_index) if output_index is not None else None
                if arg_filter is None or output_index not in tools:
                    return []
                pending_args = arg_filter.flush()
                if not pending_args:
                    return []
                return [
                    wrap(
                        {
                            "tool_calls": [
                                {"index": tools[output_index], "function": {"arguments": pending_args}}
                            ]
                        }
                    )
                ]
            if kind in {"response.completed", "response.incomplete"}:
                response_obj = data.get("response")
                if not isinstance(response_obj, dict):
                    completed = True
                    return [
                        (
                            "data: "
                            + json.dumps({"error": {"message": "Responses upstream completed without response payload."}})
                            + "\n\n"
                        ).encode()
                    ]
                result = responses_response_to_chat(response_obj)
                if "error" in result:
                    completed = True
                    return [("data: " + json.dumps(result) + "\n\n").encode()]
                collect_response_annotations(response_obj)
                pending_sources = citation_filter.flush()
                completed = True
                chunks_out = []
                for out_idx, arg_filter in tool_arg_filters.items():
                    pending_args = arg_filter.flush()
                    if pending_args and out_idx in tools:
                        chunks_out.append(
                            wrap(
                                {
                                    "tool_calls": [
                                        {"index": tools[out_idx], "function": {"arguments": pending_args}}
                                    ]
                                }
                            )
                        )
                if pending_sources:
                    chunks_out.append(wrap({"content": pending_sources}))
                chunks_out.append(
                    wrap({}, finish_reason=result["choices"][0]["finish_reason"], usage=result.get("usage"))
                )
                chunks_out.append(b"data: [DONE]\n\n")
                return chunks_out
            if kind in {"error", "response.failed"}:
                completed = True
                response_obj = data.get("response")
                error = (
                    data.get("error")
                    or (response_obj.get("error") if isinstance(response_obj, dict) else None)
                    or {"message": data.get("message", "Responses upstream failed.")}
                )
                return [("data: " + json.dumps({"error": error}) + "\n\n").encode()]
            return []

        try:
            async for chunk in source:
                raw = chunk.encode() if isinstance(chunk, str) else bytes(chunk)
                for event in framer.feed(raw).events:
                    for converted in convert(event):
                        yield converted
                if completed:
                    break
            if not completed:
                for event in framer.finish().events:
                    for converted in convert(event):
                        yield converted
            if not completed:
                yield b'data: {"error":{"message":"Responses upstream stream ended before completion."}}\n\n'
        finally:
            framer.abort()
            close = getattr(source, "aclose", None)
            if close is not None:
                await close()

    return replace_streaming_response_body(response, generate())


async def collect_responses_stream_to_chat(
    response: StreamingResponse,
    *,
    max_event_bytes: int = STREAM_EVENT_MAX_BYTES,
) -> dict:
    """Consume a Responses API SSE stream and return a single chat-completion dict."""
    source = response.body_iterator
    framer = SSEFramer(max_event_bytes=max_event_bytes)

    def handle_event(event) -> dict | None:
        if event.done:
            return None
        data = parse_sse_json(event)
        if not isinstance(data, dict):
            return None
        kind = data.get("type", event.event)
        if kind in {"response.completed", "response.incomplete"}:
            response_obj = data.get("response")
            if not isinstance(response_obj, dict):
                return {"error": {"message": "Responses upstream completed without response payload."}}
            return responses_response_to_chat(response_obj)
        if kind in {"error", "response.failed"}:
            response_obj = data.get("response")
            error = (
                data.get("error")
                or (response_obj.get("error") if isinstance(response_obj, dict) else None)
                or {"message": data.get("message", "Responses upstream failed.")}
            )
            return {"error": error}
        return None

    try:
        async for chunk in source:
            raw = chunk.encode() if isinstance(chunk, str) else bytes(chunk)
            for event in framer.feed(raw).events:
                result = handle_event(event)
                if result is not None:
                    return result
        for event in framer.finish().events:
            result = handle_event(event)
            if result is not None:
                return result
        return {"error": {"message": "Responses upstream stream ended before completion."}}
    except (SSEEventTooLarge, httpx.HTTPError, OSError, TimeoutError) as exc:
        return {"error": {"message": f"Responses upstream stream failed: {exc}"}}
    finally:
        framer.abort()
        close_response = getattr(response, "aclose", None)
        if close_response is not None:
            await close_response()
        else:
            close_iterator = getattr(source, "aclose", None)
            if close_iterator is not None:
                await close_iterator()
