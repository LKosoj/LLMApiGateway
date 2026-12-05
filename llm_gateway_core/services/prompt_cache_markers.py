"""Automatic Anthropic-style ``cache_control`` markers for chat attempts.

A provider or one of its models opts in with ``prompt_cache: "auto"``. The
gateway then marks the end of the stable prompt prefix (last tool, last system
block, last user/tool message) so the upstream can serve it from its prompt
cache. Requests that already carry client markers are left untouched.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlsplit

PROMPT_CACHE_MODES = ("auto", "off")
PROMPT_CACHE_MIN_PROMPT_TOKENS = 1024
OPENROUTER_HOST = "openrouter.ai"
# OpenRouter forwards content-part cache_control only to these model families;
# the others cache automatically and may reject the unknown field.
OPENROUTER_PROMPT_CACHE_MODEL_PREFIXES = ("anthropic/", "google/gemini")

PromptCacheDialect = Literal["anthropic", "openai"]


def _ephemeral() -> dict[str, str]:
    return {"type": "ephemeral"}


def is_openrouter_base_url(base_url: object) -> bool:
    if not isinstance(base_url, str):
        return False
    return urlsplit(base_url).hostname == OPENROUTER_HOST


def _model_metadata(provider_config: object, provider_model: str | None) -> Mapping[str, Any]:
    models = getattr(provider_config, "models", None)
    if not isinstance(models, Mapping) or provider_model is None:
        return {}
    metadata = models.get(provider_model)
    return metadata if isinstance(metadata, Mapping) else {}


def prompt_cache_dialect(provider_config: object, provider_model: str | None) -> PromptCacheDialect | None:
    """Return the payload shape markers go into, or ``None`` when unsupported."""
    if getattr(provider_config, "type", "openai") == "anthropic":
        return "anthropic"
    if not is_openrouter_base_url(getattr(provider_config, "baseUrl", None)):
        return None
    if not isinstance(provider_model, str) or not provider_model.startswith(OPENROUTER_PROMPT_CACHE_MODEL_PREFIXES):
        return None
    if _model_metadata(provider_config, provider_model).get("api_type") == "responses":
        return None
    return "openai"


def resolve_prompt_cache_mode(provider_config: object, provider_model: str | None) -> str:
    """Model metadata wins over the provider value; absent everywhere means off."""
    metadata = _model_metadata(provider_config, provider_model)
    if "prompt_cache" in metadata:
        return metadata["prompt_cache"]
    return getattr(provider_config, "prompt_cache", None) or "off"


def validate_provider_prompt_cache(provider_config: object) -> None:
    """Raise ``ValueError`` for ``prompt_cache`` values the provider cannot honor."""
    provider_value = getattr(provider_config, "prompt_cache", None)
    is_anthropic = getattr(provider_config, "type", "openai") == "anthropic"
    is_openrouter = is_openrouter_base_url(getattr(provider_config, "baseUrl", None))
    if provider_value == "auto" and not (is_anthropic or is_openrouter):
        raise ValueError(
            "prompt_cache 'auto' requires an anthropic provider or an OpenRouter baseUrl (openrouter.ai)."
        )
    models = getattr(provider_config, "models", None)
    if not isinstance(models, Mapping):
        return
    for model, metadata in models.items():
        if not isinstance(metadata, Mapping) or "prompt_cache" not in metadata:
            continue
        value = metadata["prompt_cache"]
        if value not in PROMPT_CACHE_MODES:
            raise ValueError(f"Model '{model}' prompt_cache must be 'auto' or 'off'.")
        if value == "auto" and prompt_cache_dialect(provider_config, model) is None:
            raise ValueError(
                f"Model '{model}' prompt_cache 'auto' is supported only by anthropic providers and by "
                "OpenRouter chat models anthropic/* and google/gemini*."
            )


def _blocks_have_marker(blocks: object) -> bool:
    if not isinstance(blocks, list):
        return False
    for block in blocks:
        if not isinstance(block, Mapping):
            continue
        if "cache_control" in block or _blocks_have_marker(block.get("content")):
            return True
    return False


def has_client_cache_markers(payload: Mapping[str, Any]) -> bool:
    """True when any system block, message, content block or tool has a marker."""
    if "cache_control" in payload:
        return True
    if _blocks_have_marker(payload.get("system")) or _blocks_have_marker(payload.get("tools")):
        return True
    return _blocks_have_marker(payload.get("messages"))


def _without_marker(item: object) -> object:
    if not isinstance(item, Mapping) or not (
        "cache_control" in item or _blocks_have_marker(item.get("content"))
    ):
        return item
    cleaned = {key: value for key, value in item.items() if key != "cache_control"}
    content = cleaned.get("content")
    if isinstance(content, list):
        # Non-text tool parts are serialized to JSON text by the translation,
        # marker included, as before F3; keep them untouched.
        is_tool_message = cleaned.get("role") == "tool"
        cleaned["content"] = [
            block
            if is_tool_message and not (isinstance(block, Mapping) and block.get("type") == "text")
            else _without_marker(block)
            for block in content
        ]
    return cleaned


def remove_cache_markers(payload: dict[str, Any]) -> dict[str, Any]:
    """Return ``payload`` without client markers at the levels translations read.

    Only marker keys on the payload, system blocks, tools, messages and their
    (nested) content blocks are removed; tool schemas are left alone. The input
    is returned unchanged when it carries no marker and is never mutated.
    """
    if not has_client_cache_markers(payload):
        return payload
    result = {key: value for key, value in payload.items() if key != "cache_control"}
    for field_name in ("system", "tools", "messages"):
        value = result.get(field_name)
        if isinstance(value, list):
            result[field_name] = [_without_marker(item) for item in value]
    return result


def _mark_content(content: object) -> object | None:
    """Return ``content`` with a marker on its last block, or ``None`` if unmarkable."""
    if isinstance(content, str):
        if not content:
            return None
        return [{"type": "text", "text": content, "cache_control": _ephemeral()}]
    if not isinstance(content, list) or not content:
        return None
    last = content[-1]
    if not isinstance(last, Mapping):
        return None
    # Anthropic rejects cache_control on an empty text block.
    if last.get("type") == "text" and not last.get("text"):
        return None
    marked = list(content)
    marked[-1] = {**last, "cache_control": _ephemeral()}
    return marked


def _mark_last_message(messages: list, roles: tuple[str, ...]) -> bool:
    for idx in range(len(messages) - 1, -1, -1):
        message = messages[idx]
        if not isinstance(message, Mapping) or message.get("role") not in roles:
            continue
        marked = _mark_content(message.get("content"))
        if marked is None:
            return False
        messages[idx] = {**message, "content": marked}
        return True
    return False


def apply_prompt_cache_markers(
    payload: dict[str, Any],
    dialect: PromptCacheDialect,
    *,
    prompt_tokens: int,
) -> tuple[dict[str, Any], int]:
    """Return ``(payload, added_markers)`` with up to three automatic markers.

    Anthropic allows four markers per request; three leave one spare and can
    never exceed the limit because any client marker disables auto markers.

    Copy-on-write: the template shares ``messages``/``tools`` with the client
    request and later attempts, so only fresh copies of touched items change.
    """
    if has_client_cache_markers(payload) or prompt_tokens < PROMPT_CACHE_MIN_PROMPT_TOKENS:
        return payload, 0
    result = dict(payload)
    added = 0

    # OpenRouter documents markers in content parts only; tool-level markers in
    # the OpenAI shape are unconfirmed, so tools are marked for Anthropic only.
    tools = result.get("tools")
    if dialect == "anthropic" and isinstance(tools, list) and tools and isinstance(tools[-1], Mapping):
        result["tools"] = [*tools[:-1], {**tools[-1], "cache_control": _ephemeral()}]
        added += 1

    messages = result.get("messages")
    if dialect == "anthropic":
        marked_system = _mark_content(result.get("system"))
        if marked_system is not None:
            result["system"] = marked_system
            added += 1
        if isinstance(messages, list):
            new_messages = list(messages)
            if _mark_last_message(new_messages, ("user",)):
                result["messages"] = new_messages
                added += 1
    elif isinstance(messages, list):
        new_messages = list(messages)
        system_marked = _mark_last_message(new_messages, ("system", "developer"))
        prefix_marked = _mark_last_message(new_messages, ("user", "tool"))
        if system_marked or prefix_marked:
            result["messages"] = new_messages
            added += int(system_marked) + int(prefix_marked)

    if added == 0:
        return payload, 0
    return result, added
