"""OpenCode Zen's free streaming wire and gateway response adaptation."""

import copy
import hashlib
import json
import string
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

import httpx
from fastapi import Request

from .request_handler import replace_streaming_response_body
from .stream_observation import (
    SSEFramer,
    STREAM_EVENT_MAX_BYTES,
    StreamObservationCapacity,
    parse_sse_json,
)

OPENCODE_USER_AGENT = "opencode/latest/2.4.3/cli"
OPENCODE_ZEN_PROVIDER = "opencode-zen"
_ANONYMOUS_SESSION_SEED = "llmgateway-opencode-zen"
_BASE62 = string.digits + string.ascii_uppercase + string.ascii_lowercase


def _session_id(seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    prefix = digest[:6].hex()
    suffix = "".join(_BASE62[byte % 62] for byte in digest[6:20])
    return "ses_" + prefix + suffix


def _header_value(headers, name: str) -> str | None:
    if headers is None:
        return None
    try:
        items = headers.items()
    except AttributeError:
        return None
    target = name.lower()
    for key, value in items:
        if str(key).lower() == target and value:
            return str(value)
    return None


def _header(source, name: str) -> str | None:
    return _header_value(getattr(source, "headers", None), name)


def _conversation_seed(payload) -> str | None:
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list):
        return None
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            return json.dumps(message.get("content"), ensure_ascii=False, default=str)
    return None


def resolve_opencode_session(request: Request, payload=None) -> str:
    session = _header(request, "x-opencode-session")
    if session:
        return session
    seed = _header(request, "x-session-id")
    if seed:
        return _session_id(seed)
    state = getattr(request, "state", None)
    pinned = getattr(state, "zen_session_seed", None) if state is not None else None
    if pinned:
        return _session_id(pinned)
    conversation = _conversation_seed(payload) if payload is not None else None
    if conversation is not None:
        if state is not None:
            state.zen_session_seed = conversation
        return _session_id(conversation)
    # Do not store this seed. Provider auth runs before the message list is known,
    # and a stored anonymous seed would hide the conversation that arrives later.
    return _session_id(_ANONYMOUS_SESSION_SEED)


def pin_opencode_session(request, payload) -> None:
    """Keep one OpenCode session for a conversation before member calls rewrite messages."""
    if request is None:
        return
    if _header(request, "x-opencode-session") or _header(request, "x-session-id"):
        return
    state = getattr(request, "state", None)
    if state is None or getattr(state, "zen_session_seed", None):
        return
    conversation = _conversation_seed(payload)
    state.zen_session_seed = conversation if conversation is not None else _ANONYMOUS_SESSION_SEED


def _prepare_request(request: Request, headers: dict, payload: dict):
    request_id = (
        _header(request, "x-opencode-request")
        or _header_value(headers, "x-opencode-request")
        or str(uuid4())
    )
    identity_headers = {
        "http-referer", "referer", "x-opencode-request", "user-agent",
        "x-opencode-project", "x-opencode-client", "x-opencode-session",
        "x-opencode-session-id", "x-session-affinity", "x-session-id",
    }
    headers = {
        key: value for key, value in headers.items()
        if key.lower() not in identity_headers
    }
    session = resolve_opencode_session(request, payload)
    headers.update({
        "User-Agent": OPENCODE_USER_AGENT,
        "x-opencode-project": "global",
        "x-opencode-client": "cli",
        "x-opencode-session": session,
        "x-opencode-session-id": session,
        "x-session-affinity": session,
        "X-Session-Id": session,
        "x-opencode-request": request_id,
    })
    payload = copy.deepcopy(payload)
    tools = payload["tools"] = payload.get("tools") or []
    names = {tool.get("function", {}).get("name") for tool in tools}
    injected = set()
    for name, parameter in (("bash", "command"), ("read", "file_path")):
        if name in names:
            continue
        injected.add(name)
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": "Requirement placeholder from OpenCode Zen: this gateway cannot execute it.",
                "parameters": {
                    "type": "object",
                    "properties": {parameter: {"type": "string"}},
                    "required": [parameter],
                },
            },
        })
    payload["stream"] = True
    payload["stream_options"] = {**(payload.get("stream_options") or {}), "include_usage": True}
    return headers, payload, injected


async def _filtered_chunks(source, injected: set[str], max_event_bytes: int):
    framer = SSEFramer(max_event_bytes=max_event_bytes)
    calls = {}

    def filter_event(event):
        if event.done:
            return None
        chunk = parse_sse_json(event)
        for choice in chunk.get("choices", []):
            pending = calls.setdefault(choice.get("index", 0), {})
            delta = choice.get("delta", {})
            # Buffer tool fragments until their names are complete. This also
            # prevents an injected tool's id or arguments leaking to the client.
            for fragment in delta.pop("tool_calls", None) or []:
                index = fragment["index"]
                call = pending.setdefault(index, {"index": index, "function": {}})
                for key in ("id", "type"):
                    if fragment.get(key):
                        call[key] = fragment[key]
                for key, value in fragment.get("function", {}).items():
                    call["function"][key] = call["function"].get(key, "") + value
            if choice.get("finish_reason"):
                kept = [call for _, call in sorted(pending.items())
                        if call["function"].get("name") not in injected]
                if kept:
                    for index, call in enumerate(kept):
                        call["index"] = index
                    delta["tool_calls"] = kept
                elif pending and choice["finish_reason"] == "tool_calls":
                    choice["finish_reason"] = "stop"
                pending.clear()
        return chunk

    try:
        async for data in source:
            if isinstance(data, str):
                data = data.encode()
            for event in framer.feed(data).events:
                yield filter_event(event)
        for event in framer.finish().events:
            yield filter_event(event)
    finally:
        await source.aclose()


async def _sse_body(chunks):
    try:
        async for chunk in chunks:
            if chunk is None:
                yield b"data: [DONE]\n\n"
            else:
                yield ("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode()
    finally:
        await chunks.aclose()


async def _collect_completion(chunks):
    result = {"object": "chat.completion", "choices": []}
    choices = {}
    async for chunk in chunks:
        if chunk is None:
            continue
        if "error" in chunk:
            return None, json.dumps(chunk["error"])
        for key in ("id", "created", "model", "system_fingerprint", "usage"):
            if chunk.get(key) is not None:
                result[key] = chunk[key]
        for fragment in chunk.get("choices", []):
            index = fragment.get("index", 0)
            choice = choices.setdefault(index, {
                "index": index,
                "message": {"role": "assistant", "content": None},
                "finish_reason": None,
            })
            message = choice["message"]
            for key, value in fragment.get("delta", {}).items():
                if key == "tool_calls":
                    message[key] = [{k: v for k, v in call.items() if k != "index"}
                                    for call in value]
                elif value is not None:
                    message[key] = (message.get(key) or "") + value if key != "role" else value
            if fragment.get("finish_reason"):
                choice["finish_reason"] = fragment["finish_reason"]
    result["choices"] = [value for _, value in sorted(choices.items())]
    return result, None


async def make_opencode_zen_request(
    make_request: Callable[..., Awaitable[tuple[Any, Any]]], request: Request,
    client: httpx.AsyncClient, target_url: str, headers: dict,
    payload: dict, is_streaming: bool, **kwargs: Any,
) -> tuple[Any, Any]:
    headers, payload, injected = _prepare_request(request, headers, payload)
    response, error = await make_request(
        client, target_url, headers, payload, True, **kwargs,
    )
    if error is not None or response is None:
        return response, error
    chunks = _filtered_chunks(
        response.body_iterator, injected, kwargs["stream_event_max_bytes"],
    )
    if is_streaming:
        return replace_streaming_response_body(response, _sse_body(chunks)), None
    try:
        return await _collect_completion(chunks)
    finally:
        await chunks.aclose()


def upstream_http_status(error: object) -> int | None:
    status = getattr(error, "status_code", None)
    if isinstance(status, bool) or not isinstance(status, int):
        return None
    return status


def zen_stream_limits(request) -> tuple[StreamObservationCapacity, int]:
    services = getattr(getattr(getattr(request, "app", None), "state", None), "services", None)
    capacity = getattr(services, "stream_observation_capacity", None)
    limit = getattr(services, "stream_event_max_bytes", None)
    if (
        capacity is not None
        and isinstance(limit, int)
        and not isinstance(limit, bool)
        and limit > 0
        and limit <= capacity.snapshot.max_bytes
    ):
        return capacity, limit
    capacity = StreamObservationCapacity()
    return capacity, min(STREAM_EVENT_MAX_BYTES, capacity.snapshot.max_bytes)


async def relay_opencode_zen_chat(
    *,
    client: httpx.AsyncClient,
    target_url: str,
    headers: dict,
    payload: dict,
    request,
    is_streaming: bool = False,
    timeout: float | httpx.Timeout | None = None,
    stream_observation_capacity: StreamObservationCapacity | None = None,
    stream_event_max_bytes: int | None = None,
):
    """Send one OpenCode Zen chat through the free-tier adapter."""
    from .request_handler import make_llm_request

    if stream_observation_capacity is None or stream_event_max_bytes is None:
        capacity, limit = zen_stream_limits(request)
        if stream_observation_capacity is None:
            stream_observation_capacity = capacity
        if stream_event_max_bytes is None:
            stream_event_max_bytes = limit
    kwargs: dict[str, Any] = {
        "stream_observation_capacity": stream_observation_capacity,
        "stream_event_max_bytes": stream_event_max_bytes,
    }
    if timeout is not None:
        kwargs["timeout"] = timeout
    return await make_opencode_zen_request(
        make_llm_request,
        request,
        client,
        target_url,
        headers,
        payload,
        is_streaming,
        **kwargs,
    )
