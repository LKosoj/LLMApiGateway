import asyncio
import contextlib
import json
import anyio
import time
from collections.abc import Callable
import logging
from ..config.settings import settings
from fastapi import Request
from typing import TYPE_CHECKING
from ..services.active_requests import active_request_id
from ..services.accounting import AccountingValidationError, classify_billing_policy
from ..chat.stream_observer import (
    ChunkProcessor,
    _extract_operation_from_url,
    _safe_stream_request_id,
)
from ..chat.accounting import (
    CHAT_TERMINAL_HANDOFF_STATE_KEY,
    ChatStreamDialect,
    ChatTerminalOwner,
    bind_chat_request,
    build_chat_response_observation,
    install_chat_terminal_handoff,
    release_chat,
    take_chat_terminal_owner,
)
from ..middleware.accounting_admission import (
    get_accounting_request_context,
    resolve_effective_http_route,
)
from ..middleware.response_observation import (
    ResponseObservationStateError,
    ResponseStart,
    TransportResult,
    WireMode,
    captured_request_body,
    enable_request_capture,
    publish_response_observation,
)
from ..services.runtime_config import AppServices, RuntimeSnapshot
from ..utils.gzip_utils import GzipPayloadTooLarge, decompress_gzip_bounded
from ..utils.log_redaction import (
    safe_exception_type_name,
)
from ..utils.usage_tracking import (
    estimate_prompt_tokens,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..services.active_requests import ActiveRequestsRegistry
    from ..services.task_supervisor import TaskSupervisor

# Upper bound for waiting on the chunk-processing task during shutdown of a streaming
# response. Guards against indefinite hangs if the worker is blocked on disk I/O or
# blocking token calculation — observability must not become a liveness hazard.
CHUNK_PROCESSOR_JOIN_TIMEOUT_SECONDS = 5.0


def _decode_body(body_bytes: bytes, headers: dict) -> str:
    """Safely decode request body, handling optional GZIP compression."""
    if not body_bytes:
        return ""

    content_encoding = headers.get("content-encoding", "").lower()
    try:
        if "gzip" in content_encoding:
            body_bytes = decompress_gzip_bounded(
                body_bytes,
                settings.max_request_body_bytes,
            )

        return body_bytes.decode("utf-8", errors="replace")
    except GzipPayloadTooLarge as exc:
        logger.warning("Skipping chat log body decode: %s", exc)
        return ""
    except Exception as e:
        logger.debug(f"Failed to decode or decompress request body: {e}")
        return body_bytes.decode("utf-8", errors="replace")




def _chat_stream_dialect(url_path: str) -> ChatStreamDialect:
    path = url_path.rstrip("/")
    if path.endswith(("/chat/completions", "/video/analyze")):
        return ChatStreamDialect.OPENAI
    if path.endswith("/messages"):
        return ChatStreamDialect.ANTHROPIC
    if path.endswith("/responses"):
        return ChatStreamDialect.RESPONSES
    raise ValueError("unsupported chat accounting route")


async def _release_chat_owner(
    owner: ChatTerminalOwner,
    *,
    primary_error: BaseException | None = None,
) -> None:
    try:
        await release_chat(owner)
    except BaseException:
        if primary_error is None:
            raise


def _extract_responses_output_text(output_items: object) -> str:
    if not isinstance(output_items, list):
        return ""

    text_parts: list[str] = []
    for item in output_items:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue

        content = item.get("content")
        if not isinstance(content, list):
            continue

        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") not in {"output_text", "text"}:
                continue
            text = block.get("text")
            if isinstance(text, str):
                text_parts.append(text)

    return "".join(text_parts)


def _extract_response_text_for_log(response_data: dict) -> str:
    if "choices" in response_data and isinstance(response_data["choices"], list):
        first_choice = response_data["choices"][0] if response_data["choices"] else {}
        if isinstance(first_choice, dict):
            message = first_choice.get("message", {})
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return content

    content = response_data.get("content")
    if isinstance(content, list):
        text_parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        if text_parts:
            return "".join(text_parts)

    return _extract_responses_output_text(response_data.get("output"))


def _schedule_active_request_prompt_estimate(
    request_id: str | None,
    registry: "ActiveRequestsRegistry",
    task_supervisor: "TaskSupervisor",
    req_body_str: str,
    gateway_model: str | None,
    *,
    on_estimated: Callable[[int], None] | None = None,
) -> asyncio.Task | None:
    """Reflect an estimated prompt token count on the in-flight usage record.

    Tiktoken encoding of a large body can take hundreds of milliseconds, so it
    runs in a worker thread as a background task instead of delaying the
    request path; the update is a no-op if the request finishes first.
    """
    if not req_body_str or (not request_id and on_estimated is None):
        return None

    async def _estimate_and_update() -> None:
        try:
            estimated = await anyio.to_thread.run_sync(
                estimate_prompt_tokens, req_body_str, gateway_model
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("ChatLogging: failed to estimate in-flight prompt tokens")
            return
        if estimated > 0:
            if on_estimated is not None:
                on_estimated(estimated)
            if request_id:
                registry.update(
                    request_id,
                    prompt_tokens=estimated,
                    total_tokens=estimated,
                    is_estimated=True,
                )

    return task_supervisor.create_task(
        _estimate_and_update(),
        name="chat-prompt-estimate",
    )


class _ChatResponseLifecycle:
    __slots__ = (
        "_active_registry",
        "_binding_attempted",
        "_chunk_processor",
        "_config_loader",
        "_cost_rate_registry",
        "_estimated_prompt_tokens",
        "_gateway_model",
        "_operation",
        "_owner",
        "_prompt_estimate_task",
        "_req_body_str",
        "_req_headers",
        "_request",
        "_request_id",
        "_request_started_at",
        "_route_template",
        "_services",
        "_transport_finished",
        "_wire_mode",
    )

    def __init__(
        self,
        *,
        request: Request,
        services: AppServices,
        runtime_snapshot: RuntimeSnapshot,
        owner: ChatTerminalOwner,
        route_template: str,
        operation: str,
    ) -> None:
        self._request = request
        self._services = services
        self._owner = owner
        self._route_template = route_template
        self._operation = operation
        self._config_loader = runtime_snapshot.config_loader
        self._cost_rate_registry = runtime_snapshot.cost_rate_registry
        self._active_registry = services.active_requests_registry
        self._request_id = active_request_id(request)
        self._request_started_at = time.monotonic()
        self._binding_attempted = False
        self._gateway_model: str | None = None
        self._req_headers: dict = {}
        self._req_body_str = ""
        self._estimated_prompt_tokens: int | None = None
        self._prompt_estimate_task: asyncio.Task | None = None
        self._chunk_processor: ChunkProcessor | None = None
        self._transport_finished = False
        self._wire_mode: WireMode | None = None

    def _set_estimated_prompt_tokens(self, estimated: int) -> None:
        self._estimated_prompt_tokens = estimated
        if self._chunk_processor is not None:
            self._chunk_processor.estimated_prompt_tokens = estimated

    def bind_request(self, *, allow_incomplete: bool = False) -> None:
        if self._binding_attempted:
            return

        self._req_headers = dict(self._request.headers)
        if self._route_template == '/v1/video/analyze':
            decoded_body = json.dumps(getattr(self._request.state, 'video_analysis_metadata', {}))
        else:
            try:
                request_body = captured_request_body(self._request.scope)
            except ResponseObservationStateError:
                if not allow_incomplete:
                    raise
                request_body = b""
            decoded_body = _decode_body(request_body, self._req_headers)
        gateway_model: object = None
        streaming: object = False
        try:
            payload = json.loads(decoded_body)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            gateway_model = payload.get("model")
            streaming = payload.get("stream", False)

        if isinstance(streaming, bool) and isinstance(gateway_model, str):
            try:
                bind_chat_request(
                    self._owner,
                    gateway_model=gateway_model,
                    streaming=streaming,
                    dialect=_chat_stream_dialect(self._route_template),
                )
            except AccountingValidationError:
                pass
            else:
                self._gateway_model = gateway_model

        self._binding_attempted = True
        self._active_registry.update(
            self._request_id,
            gateway_model=self._gateway_model,
            operation=self._operation,
        )
        if settings.log_chat_messages:
            self._req_body_str = decoded_body
            self._prompt_estimate_task = _schedule_active_request_prompt_estimate(
                self._request_id,
                self._active_registry,
                self._services.task_supervisor,
                self._req_body_str,
                self._gateway_model,
            )
        else:
            self._req_body_str = ""
            if decoded_body:
                self._prompt_estimate_task = _schedule_active_request_prompt_estimate(
                    self._request_id,
                    self._active_registry,
                    self._services.task_supervisor,
                    decoded_body,
                    self._gateway_model,
                    on_estimated=self._set_estimated_prompt_tokens,
                )

    def _ensure_chunk_processor(self, start: ResponseStart) -> ChunkProcessor:
        wire_mode = start.wire_mode
        self.bind_request(allow_incomplete=start.status_code >= 400)
        if self._wire_mode is not None and self._wire_mode is not wire_mode:
            raise AccountingValidationError
        if self._chunk_processor is None:
            processor = ChunkProcessor(
                self._req_headers,
                self._req_body_str,
                wire_mode is WireMode.SSE,
                services=self._services,
                config_loader=self._config_loader,
                cost_rate_registry=self._cost_rate_registry,
                provider_name=getattr(
                    self._request.state,
                    "llmgateway_provider",
                    None,
                ),
                provider_model=getattr(
                    self._request.state,
                    "llmgateway_provider_model",
                    None,
                ),
                gateway_model=self._gateway_model,
                operation=self._operation,
                api_key_id=getattr(self._request.state, "api_key_id", None),
                request=self._request,
            )
            if self._estimated_prompt_tokens is not None:
                processor.estimated_prompt_tokens = self._estimated_prompt_tokens
            processor.start()
            self._chunk_processor = processor
            self._wire_mode = wire_mode
        return self._chunk_processor

    async def observe_body_chunk(self, start: ResponseStart, body: bytes) -> None:
        processor = self._ensure_chunk_processor(start)
        await processor.enqueue_chunk(body)

    async def finish_transport(self, result: TransportResult) -> None:
        if not isinstance(result, TransportResult):
            raise AccountingValidationError
        if self._transport_finished:
            return
        self._transport_finished = True
        try:
            processor = self._chunk_processor
            task = self._prompt_estimate_task
            if task is not None and not task.done():
                if (
                    _has_known_prompt_tokens(processor)
                    or processor is None
                    or settings.log_chat_messages
                ):
                    task.cancel()
                else:
                    with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                        await asyncio.wait_for(
                            asyncio.shield(task),
                            timeout=CHUNK_PROCESSOR_JOIN_TIMEOUT_SECONDS,
                        )
            if processor is None:
                return
            processor.tokens_usage["duration_ms"] = int(
                (time.monotonic() - self._request_started_at) * 1000
            )
            await processor.finish()
            completed = await processor.wait(CHUNK_PROCESSOR_JOIN_TIMEOUT_SECONDS)
            if completed:
                task_exception = processor.task_exception()
                if task_exception is not None:
                    logger.error(
                        "Stream observation task failed type=%s request_id=%s",
                        safe_exception_type_name(task_exception),
                        _safe_stream_request_id(self._request),
                    )
            else:
                logger.warning(
                    "ChunkProcessor did not finish within %.1fs; "
                    "leaving it running to avoid blocking the event loop.",
                    CHUNK_PROCESSOR_JOIN_TIMEOUT_SECONDS,
                )
        finally:
            if (
                self._prompt_estimate_task is not None
                and not self._prompt_estimate_task.done()
            ):
                self._prompt_estimate_task.cancel()
            self._active_registry.finish(self._request_id)


def _has_known_prompt_tokens(processor: ChunkProcessor | None) -> bool:
    if processor is None:
        return False
    prompt_tokens = processor.tokens_usage.get("prompt_tokens")
    return (
        isinstance(prompt_tokens, (int, float))
        and not isinstance(prompt_tokens, bool)
        and prompt_tokens > 0
    )


async def prepare_chat_response_observation(request: Request) -> None:
    """Publish the exact chat terminal owner before endpoint execution."""
    effective_route = resolve_effective_http_route(
        request.scope,
        request.app.router.routes,
    )
    if effective_route is None:
        return
    billing_policy = classify_billing_policy(
        effective_route.method,
        effective_route.route_template,
    )
    if billing_policy is None or billing_policy.operation != "chat":
        return

    operation = _extract_operation_from_url(effective_route.route_template)
    if operation is None:
        raise AccountingValidationError
    accounting_context = get_accounting_request_context(request.scope)
    if (
        accounting_context is None
        or accounting_context.method != effective_route.method
        or accounting_context.route_template != effective_route.route_template
        or accounting_context.policy != billing_policy
    ):
        raise AccountingValidationError
    try:
        services = request.app.state.services
        runtime_snapshot = request.state.runtime_snapshot
    except (AttributeError, KeyError, TypeError):
        raise AccountingValidationError from None
    if not isinstance(services, AppServices) or not isinstance(
        runtime_snapshot,
        RuntimeSnapshot,
    ):
        raise AccountingValidationError

    if effective_route.route_template != '/v1/video/analyze':
        enable_request_capture(request.scope, settings.max_request_body_bytes)
    owner = take_chat_terminal_owner(request)
    handoff = None
    try:
        handoff = install_chat_terminal_handoff(request)
        lifecycle = _ChatResponseLifecycle(
            request=request,
            services=services,
            runtime_snapshot=runtime_snapshot,
            owner=owner,
            route_template=effective_route.route_template,
            operation=operation,
        )
        observation = build_chat_response_observation(
            owner,
            handoff,
            services,
            bind_request=lifecycle.bind_request,
            observe_body_chunk=lifecycle.observe_body_chunk,
            transport_finished=lifecycle.finish_transport,
        )
        publish_response_observation(request.scope, observation)
    except BaseException as exc:
        state = request.scope.get("state")
        if (
            handoff is not None
            and isinstance(state, dict)
            and state.get(CHAT_TERMINAL_HANDOFF_STATE_KEY) is handoff
        ):
            del state[CHAT_TERMINAL_HANDOFF_STATE_KEY]
        await _release_chat_owner(owner, primary_error=exc)
        raise
