"""Ручная проверка провайдера из редактора правил (master-only).

Тест не трогает состояние маршрутизации (cooldown, предохранитель, health,
статистику) и не пишет accounting/usage: это ручная проверка, а не запрос
клиента шлюза.
"""
from __future__ import annotations

import logging
import re
import time
from urllib.parse import urlsplit
from types import SimpleNamespace
from typing import Any, Literal

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_gateway_core.api.v1.stats import (
    _build_health_probe_request,
    _capture_app_services,
    _capture_runtime_snapshot,
    _is_master_caller,
    _resolve_health_probe_api_keys,
)
from llm_gateway_core.config.loader import ProviderDetails
from llm_gateway_core.services.http_client_factory import close_http_clients, create_proxy_http_clients
from llm_gateway_core.services.opencode_zen import (
    OPENCODE_ZEN_PROVIDER,
    relay_opencode_zen_chat,
    upstream_http_status,
)
from llm_gateway_core.services.provider_auth import resolve_provider_auth_headers
from llm_gateway_core.services.provider_models import ProviderModelsService

logger = logging.getLogger(__name__)

provider_test_router = APIRouter()

CHAT_TIMEOUT_SECONDS = 30.0
CHAT_MAX_TOKENS = 16
ERROR_MAX_CHARS = 300
REPLY_PREVIEW_MAX_CHARS = 200
_MASKED_RE = re.compile(r"^[\s*•●·]*$")


class ProviderTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provider: str = Field(min_length=1)
    model: str | None = None
    mode: Literal["models", "chat"]
    draft: dict[str, Any] | None = None


def _is_blank_or_masked(value: Any) -> bool:
    return value is None or (isinstance(value, str) and bool(_MASKED_RE.match(value)))


def _normalize_url(value: Any) -> str:
    """Для сравнения адресов: без пробелов, хвостового слэша и регистра схемы/хоста."""
    if not isinstance(value, str):
        return ""
    parts = urlsplit(value.strip())
    path = parts.path.rstrip("/")
    query = f"?{parts.query}" if parts.query else ""
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}{path}{query}"


def _same_destination(draft: dict[str, Any], saved: ProviderDetails) -> bool:
    return (
        _normalize_url(draft.get("baseUrl")) == _normalize_url(saved.baseUrl)
        and _normalize_url(draft.get("proxy")) == _normalize_url(saved.proxy)
    )


def _build_provider_config(
    body: ProviderTestRequest,
    saved: ProviderDetails | None,
) -> ProviderDetails:
    if body.draft is None:
        if saved is None:
            raise HTTPException(status_code=404, detail=f"Provider '{body.provider}' not found.")
        return saved
    draft = {key: value for key, value in body.draft.items() if key != "name"}
    if saved is not None and _is_blank_or_masked(draft.get("apikey")) and not draft.get("upstream_key_pools"):
        draft.pop("apikey", None)
        if (saved.apikey or saved.upstream_key_pools) and not _same_destination(draft, saved):
            # сохранённый ключ нельзя отправлять на другой адрес или через другой прокси
            raise HTTPException(
                status_code=422,
                detail="Укажите ключ для изменённого адреса или прокси: сохранённый ключ на новый адрес не отправляется.",
            )
        if saved.apikey:
            draft["apikey"] = saved.apikey
        if saved.upstream_key_pools:
            draft["upstream_key_pools"] = {
                name: pool.model_dump(mode="json") for name, pool in saved.upstream_key_pools.items()
            }
    try:
        return ProviderDetails.model_validate(draft)
    except ValidationError as exc:
        # input в ошибках pydantic может содержать ключ, поэтому берём только loc и msg
        details = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise HTTPException(status_code=422, detail=f"Invalid provider draft: {details}") from None


def _scrub(text: str, secrets: list[str]) -> str:
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    text = " ".join(text.split())
    if len(text) > ERROR_MAX_CHARS:
        text = text[:ERROR_MAX_CHARS] + "..."
    return text


def _result(
    *,
    ok: bool,
    started: float,
    status_code: int | None = None,
    error: str | None = None,
    models: list[str] | None = None,
    reply_preview: str | None = None,
) -> dict[str, Any]:
    return {
        "ok": ok,
        "status_code": status_code,
        "latency_ms": int((time.monotonic() - started) * 1000),
        "error": error,
        "models": models,
        "reply_preview": reply_preview,
    }


def _extract_reply(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            return content
    content = payload.get("content")  # anthropic
    if isinstance(content, list):
        parts = [p.get("text") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
        return "".join(parts)
    return None


async def _run_models(request, body, provider_config, http_client, api_key, secrets, started):
    auth_headers = await resolve_provider_auth_headers(
        request,
        provider_name=body.provider,
        provider_config=provider_config,
        api_key=api_key,
    )
    # Отдельный сервис без кэша: проверяем живое подключение, кэш шлюза не трогаем.
    try:
        entries = await ProviderModelsService()._fetch_model_entries(
            body.provider, provider_config, http_client, auth_headers=auth_headers
        )
    except ValueError as exc:
        message = str(exc)
        match = re.search(r"HTTP (\d{3})", message)
        return _result(
            ok=False,
            started=started,
            status_code=int(match.group(1)) if match else None,
            error=_scrub(message, secrets),
        )
    return _result(ok=True, started=started, status_code=200, models=list(entries.keys()))


async def _run_chat(request, body, provider_config, http_client, api_key, secrets, started):
    url, headers, payload = _build_health_probe_request(
        provider_config, body.model, api_key, body.provider
    )
    payload = {**payload, "max_tokens": CHAT_MAX_TOKENS}
    try:
        if body.provider == OPENCODE_ZEN_PROVIDER:
            services = _capture_app_services(request)
            response, error = await relay_opencode_zen_chat(
                client=http_client,
                target_url=url,
                headers=dict(headers),
                payload=payload,
                request=SimpleNamespace(headers={}, state=SimpleNamespace()),
                is_streaming=False,
                timeout=CHAT_TIMEOUT_SECONDS,
                stream_observation_capacity=services.stream_observation_capacity,
                stream_event_max_bytes=services.stream_event_max_bytes,
            )
            if error is None and isinstance(response, dict):
                preview = _extract_reply(response)
                return _result(
                    ok=True, started=started, status_code=200,
                    reply_preview=preview[:REPLY_PREVIEW_MAX_CHARS] if preview else None,
                )
            status = upstream_http_status(error)
            text = f"HTTP {status}" if status is not None else type(error).__name__
            return _result(ok=False, started=started, status_code=status, error=_scrub(text, secrets))
        response = await http_client.post(url, headers=headers, json=payload, timeout=CHAT_TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        return _result(ok=False, started=started, error=_scrub(f"{type(exc).__name__}: {exc}", secrets))
    if response.status_code >= 400:
        return _result(
            ok=False,
            started=started,
            status_code=response.status_code,
            error=_scrub(f"HTTP {response.status_code}: {response.text}", secrets),
        )
    try:
        preview = _extract_reply(response.json())
    except ValueError:
        return _result(
            ok=False, started=started, status_code=response.status_code,
            error="Provider returned invalid JSON.",
        )
    return _result(
        ok=True,
        started=started,
        status_code=response.status_code,
        reply_preview=preview[:REPLY_PREVIEW_MAX_CHARS] if preview else "",
    )


@provider_test_router.post("/admin/provider-test", tags=["Admin Provider Test"])
async def run_provider_test(request: Request, body: ProviderTestRequest):
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="Provider test requires the master API key.")
    if body.mode == "chat" and not body.model:
        raise HTTPException(status_code=422, detail="Field 'model' is required for chat mode.")

    services = _capture_app_services(request)
    runtime_snapshot = _capture_runtime_snapshot(request)
    saved = runtime_snapshot.config_loader.providers_config.get(body.provider)
    provider_config = _build_provider_config(body, saved)

    api_keys = _resolve_health_probe_api_keys(provider_config, None)
    api_key = api_keys[0]
    secrets = [key for key in api_keys if key]

    temp_clients: dict[str, httpx.AsyncClient] = {}
    started = time.monotonic()
    try:
        if body.draft is not None and (saved is None or saved.proxy != provider_config.proxy):
            # у черновика свой прокси, готового клиента в снапшоте для него нет
            temp_clients = await create_proxy_http_clients({body.provider: provider_config})
            http_client = temp_clients.get(body.provider) or services.http_client
        else:
            http_client = runtime_snapshot.proxy_http_clients.get(body.provider, services.http_client)
        runner = _run_models if body.mode == "models" else _run_chat
        return await runner(request, body, provider_config, http_client, api_key, secrets, started)
    except HTTPException:
        raise
    except Exception as exc:
        safe_text = _scrub(f"{type(exc).__name__}: {exc}", secrets)
        # трейс не пишем: текст исключения в нём не очищен от ключей
        logger.error("Provider test failed for '%s': %s", body.provider, safe_text)
        return _result(ok=False, started=started, error=safe_text)
    finally:
        if temp_clients:
            await close_http_clients(temp_clients)
