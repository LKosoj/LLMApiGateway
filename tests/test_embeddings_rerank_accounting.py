from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from llm_gateway_core.api.v1 import embeddings
from llm_gateway_core.config.loader import OperationRoute
from llm_gateway_core.db.tokens_usage_db import TokensUsageDB
from llm_gateway_core.api.v1.operation_proxy import DownstreamHTTPException
from llm_gateway_core.middleware.accounting_admission import (
    ACCOUNTING_REQUEST_CONTEXT_STATE_KEY,
    AccountingRequestContext,
)
from llm_gateway_core.middleware.response_observation import (
    ResponseObservationMiddleware,
)
from llm_gateway_core.services.accounting import (
    DEFAULT_OPERATION_COST_USD,
    AccountingReceipt,
    AccountingReservation,
    CostSource,
    ProjectionStatus,
    SourceStatus,
    classify_billing_policy,
)
from llm_gateway_core.services.request_handler import OperationDispatcher
from llm_gateway_core.utils.usage_tracking import ModelCostRates, build_model_cost_rate_registry
from tests._async_compat import run_async
from tests.runtime_test_support import make_app_services, make_runtime_snapshot


def _route(provider: str = "provider-a", model: str = "model-a") -> OperationRoute:
    return OperationRoute(
        provider=provider,
        model=model,
        target_path=f"/{model}",
    )


def _request(
    path: str,
    *,
    cost_rate_registry: dict[tuple[str, str], ModelCostRates] | None = None,
    include_accounting_context: bool = True,
) -> tuple[Request, object]:
    policy = classify_billing_policy("POST", path)
    assert policy is not None
    context = AccountingRequestContext(
        method="POST",
        route_template=path,
        policy=policy,
        request_id="request-1",
        reservation=AccountingReservation(
            reservation_id="reservation-1",
            request_id="request-1",
            api_key_id=7,
            reserved_usd=1.0,
        ),
        x_title="tgBot",
    )
    services = make_app_services()
    services.accounting_service.release.return_value = True
    snapshot = make_runtime_snapshot(
        cost_rate_registry=cost_rate_registry or {},
    )
    app = FastAPI()
    app.state.services = services
    state: dict[str, object] = {
        "llmgateway_request_id": "request-1",
        "runtime_snapshot": snapshot,
    }
    if include_accounting_context:
        state[ACCOUNTING_REQUEST_CONTEXT_STATE_KEY] = context
    return (
        Request(
            {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "root_path": "",
                "headers": [],
                "client": ("127.0.0.1", 1234),
                "server": ("testserver", 80),
                "app": app,
                "state": state,
            }
        ),
        services,
    )


def _install_successful_commit(service, *, before_return=None) -> None:
    async def commit(_reservation, event):
        if before_return is not None:
            before_return(event)
        return AccountingReceipt(
            source_status=SourceStatus.ACCEPTED,
            projection_status=ProjectionStatus.APPLIED,
            event_id=event.event_id,
            billing_fingerprint=event.billing_fingerprint,
            usage_row_id=1,
        )

    service.commit.side_effect = commit


@contextmanager
def _endpoint_dependencies(
    request_body: dict,
    routes: list[OperationRoute],
    downstream_result: object,
):
    dispatcher = Mock(spec=OperationDispatcher)
    dispatcher.lookup_routes.return_value = routes
    dispatcher.build_target_url.side_effect = (
        lambda route, _provider_config: f"https://{route.provider}.example{route.target_path}"
    )
    dispatcher.build_headers.return_value = {}
    dispatcher.build_payload.side_effect = (
        lambda body, route, _operation: {**body, "model": route.model}
    )
    dispatcher.set_request_state.return_value = None
    config_loader = SimpleNamespace(
        providers_config={route.provider: object() for route in routes}
    )
    downstream = AsyncMock()
    if isinstance(downstream_result, list):
        downstream.side_effect = downstream_result
    else:
        downstream.return_value = downstream_result

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                embeddings,
                "read_json_request_body",
                AsyncMock(return_value=request_body),
            )
        )
        stack.enter_context(patch.object(embeddings, "enforce_virtual_key_access"))
        stack.enter_context(
            patch.object(
                embeddings,
                "_get_operation_runtime",
                return_value=(dispatcher, Mock(), config_loader, {}),
            )
        )
        stack.enter_context(
            patch.object(
                embeddings,
                "resolve_provider_auth_headers",
                AsyncMock(return_value={}),
            )
        )
        stack.enter_context(
            patch.object(embeddings, "proxy_json_to_downstream", downstream)
        )
        yield dispatcher, downstream


def _response_json(response) -> dict:
    return json.loads(response.body)


async def _run_response(
    request: Request,
    response,
    *,
    before_send=None,
) -> list[dict[str, object]]:
    messages: list[dict[str, object]] = []

    async def app(scope, receive, send) -> None:
        await response(scope, receive, send)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, object]) -> None:
        if before_send is not None:
            before_send(message)
        messages.append(message)

    await ResponseObservationMiddleware(app)(request.scope, receive, send)
    return messages


def _body_bytes(messages: list[dict[str, object]]) -> bytes:
    return b"".join(
        message.get("body", b"")
        for message in messages
        if message.get("type") == "http.response.body"
    )


def _assert_no_legacy_writes(services) -> None:
    services.tokens_usage_db.insert_usage.assert_not_called()
    services.tokens_usage_db.insert_usage_once.assert_not_called()
    services.api_keys_db.record_spent.assert_not_called()


@pytest.mark.parametrize(
    ("usage", "registry", "expected_cost", "expected_source"),
    [
        (
            {"prompt_tokens": 4, "total_tokens": 4, "cost": 0},
            {},
            0.0,
            CostSource.UPSTREAM,
        ),
        (
            {"prompt_tokens": 4, "total_tokens": 4},
            {("provider-a", "model-a"): ModelCostRates(1.5, 2.5)},
            0.000006,
            CostSource.TOKEN_REGISTRY,
        ),
    ],
)
def test_buffered_embeddings_commits_upstream_or_registry_cost(
    usage: dict,
    registry: dict[tuple[str, str], ModelCostRates],
    expected_cost: float,
    expected_source: CostSource,
) -> None:
    async def scenario() -> None:
        request, services = _request(
            "/v1/embeddings",
            cost_rate_registry=registry,
        )
        _install_successful_commit(services.accounting_service)
        downstream_payload = {
            "data": [{"embedding": [0.1], "index": 0}],
            "usage": usage,
        }
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"]},
            [_route()],
            (downstream_payload, 200),
        ):
            response = await embeddings.create_embeddings(request)

        services.accounting_service.commit.assert_not_awaited()
        await _run_response(request, response)
        assert response.status_code == 200
        assert _response_json(response) == downstream_payload
        services.accounting_service.commit.assert_awaited_once()
        services.accounting_service.release.assert_not_awaited()
        event = services.accounting_service.commit.await_args.args[1]
        assert event.provider == "provider-a"
        assert event.model == "model-a"
        assert event.usage.cost == expected_cost
        assert event.usage.duration_ms is not None
        assert event.cost_source is expected_source
        assert event.x_title == "tgBot"
        _assert_no_legacy_writes(services)

    run_async(scenario())


@pytest.mark.parametrize("upstream_cost", [None, 0])
@pytest.mark.parametrize(
    ("path", "model", "endpoint", "request_body", "response_data"),
    [
        (
            "/v1/embeddings",
            "Qwen/Qwen3-Embedding-0.6B",
            embeddings.create_embeddings,
            {"model": "llmgateway/embedding", "input": "example"},
            [{"embedding": [0.1], "index": 0}],
        ),
        (
            "/v1/rerank",
            "Qwen/Qwen3-Reranker-0.6B",
            embeddings.create_rerank,
            {"model": "llmgateway/rerank", "query": "example", "documents": ["example"]},
            [{"index": 0, "score": 0.98}],
        ),
    ],
)
def test_cloudru_records_configured_token_price(
    tmp_path, monkeypatch, upstream_cost, path, model, endpoint, request_body, response_data,
):
    monkeypatch.setenv("GATEWAY_DB_DIR", str(tmp_path))
    usage_db = TokensUsageDB("cloudru-usage.db")
    config = Path(__file__).resolve().parents[1] / "examples" / "config" / "providers.json"
    cloudru = next(item["cloudru"] for item in json.loads(config.read_text()) if "cloudru" in item)
    registry = build_model_cost_rate_registry({"cloudru": cloudru})
    route = _route("cloudru", model)
    assert registry[(route.provider, route.model)] == ModelCostRates(0.010675, 0)
    usage = {"prompt_tokens": 20600, "total_tokens": 20600}
    if upstream_cost is not None:
        usage["cost"] = upstream_cost

    async def scenario():
        request, services = _request(path, cost_rate_registry=registry)
        _install_successful_commit(services.accounting_service, before_return=usage_db.accept_accounting_event)
        with _endpoint_dependencies(
            request_body,
            [route],
            ({"data": response_data, "usage": usage}, 200),
        ):
            response = await endpoint(request)
        assert response.status_code == 200
        await _run_response(request, response)
        event = services.accounting_service.commit.await_args.args[1]
        expected_cost = 0.000219905 if upstream_cost is None else upstream_cost
        assert event.cost_source is (CostSource.TOKEN_REGISTRY if upstream_cost is None else CostSource.UPSTREAM)
        record, = await usage_db.get_latest_usage_records()
        assert record["prompt_tokens"] == 20600
        assert record["cost"] == pytest.approx(expected_cost)

    run_async(scenario())


@pytest.mark.parametrize(
    ("downstream_payload", "registry"),
    [
        (
            {"usage": {"prompt_tokens": 2, "total_tokens": 2, "cost": "bad"}},
            {("provider-a", "model-a"): ModelCostRates(1.0, 1.0)},
        ),
        ({"data": []}, {}),
    ],
)
def test_buffered_embeddings_fails_closed_for_invalid_or_missing_cost_usage(
    downstream_payload: dict,
    registry: dict[tuple[str, str], ModelCostRates],
) -> None:
    async def scenario() -> None:
        request, services = _request(
            "/v1/embeddings",
            cost_rate_registry=registry,
        )
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"]},
            [_route()],
            (downstream_payload, 200),
        ):
            response = await embeddings.create_embeddings(request)

        await _run_response(request, response)
        assert response.status_code == 503
        assert _response_json(response)["error"]["code"] == "accounting_unavailable"
        services.accounting_service.commit.assert_not_awaited()
        services.accounting_service.release.assert_awaited_once()
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_buffered_embeddings_uses_default_cost_when_registry_price_missing() -> None:
    async def scenario() -> None:
        request, services = _request(
            "/v1/embeddings",
            cost_rate_registry={},
        )
        _install_successful_commit(services.accounting_service)
        downstream_payload = {
            "usage": {
                "prompt_tokens": 2,
                "total_tokens": 2,
                "prompt_tokens_details": None,
            }
        }
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"]},
            [_route()],
            (downstream_payload, 200),
        ):
            response = await embeddings.create_embeddings(request)

        await _run_response(request, response)
        assert response.status_code == 200
        assert _response_json(response) == downstream_payload
        services.accounting_service.commit.assert_awaited_once()
        services.accounting_service.release.assert_not_awaited()
        event = services.accounting_service.commit.await_args.args[1]
        assert event.usage.cost == DEFAULT_OPERATION_COST_USD
        assert event.usage.cost_unavailable is True
        assert event.cost_source is CostSource.OPERATION_DEFAULT
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_buffered_rerank_normalizes_before_committing_raw_usage() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/rerank")
        _install_successful_commit(services.accounting_service)
        downstream_payload = {
            "results": [{"index": 1, "relevance_score": 0.98}],
            "usage": {"input_tokens": 3, "total_tokens": 3, "cost": 0},
        }
        with _endpoint_dependencies(
            {
                "model": "gateway-rerank",
                "query": "query",
                "documents": ["A", "B"],
            },
            [_route()],
            (downstream_payload, 200),
        ):
            response = await embeddings.create_rerank(request)

        services.accounting_service.commit.assert_not_awaited()
        await _run_response(request, response)
        assert response.status_code == 200
        assert _response_json(response) == {"data": [{"index": 1, "score": 0.98}]}
        event = services.accounting_service.commit.await_args.args[1]
        assert event.operation == "rerank"
        assert event.usage.prompt_tokens == 3
        assert event.cost_source is CostSource.UPSTREAM
        services.accounting_service.release.assert_not_awaited()
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_rerank_normalization_failure_releases_without_commit() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/rerank")
        downstream_payload = {
            "results": [{"index": 0, "relevance_score": "not-a-score"}],
            "usage": {"input_tokens": 3, "total_tokens": 3, "cost": 0},
        }
        with _endpoint_dependencies(
            {
                "model": "gateway-rerank",
                "query": "query",
                "documents": ["A"],
            },
            [_route()],
            (downstream_payload, 200),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await embeddings.create_rerank(request)

        assert exc_info.value.status_code == 502
        services.accounting_service.commit.assert_not_awaited()
        services.accounting_service.release.assert_awaited_once()
        _assert_no_legacy_writes(services)

    run_async(scenario())


@pytest.mark.parametrize("upstream_status", [400, 401, 403, 404, 413, 422, 429, 500, 502, 503])
def test_embeddings_fallback_commits_only_final_route_identity(upstream_status: int) -> None:
    async def scenario() -> None:
        request, services = _request("/v1/embeddings")
        _install_successful_commit(services.accounting_service)
        routes = [
            _route("provider-a", "model-a"),
            _route("provider-b", "model-b"),
        ]
        downstream_payload = {
            "data": [],
            "usage": {"prompt_tokens": 2, "total_tokens": 2, "cost": 0},
        }
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"]},
            routes,
            [DownstreamHTTPException(upstream_status), (downstream_payload, 200)],
        ) as (_, downstream):
            response = await embeddings.create_embeddings(request)

        services.accounting_service.commit.assert_not_awaited()
        await _run_response(request, response)
        assert response.status_code == 200
        assert downstream.await_count == 2
        event = services.accounting_service.commit.await_args.args[1]
        assert event.provider == "provider-b"
        assert event.model == "model-b"
        services.accounting_service.commit.assert_awaited_once()
        services.accounting_service.release.assert_not_awaited()
        _assert_no_legacy_writes(services)
        _assert_route_switch(services, "embeddings")

    run_async(scenario())


def test_embeddings_fallback_on_route_accounting_error() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/embeddings")
        _install_successful_commit(services.accounting_service)
        routes = [
            _route("provider-a", "model-a"),
            _route("provider-b", "model-b"),
        ]
        valid_payload = {
            "data": [{"embedding": [0.1], "index": 0}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2, "cost": 0},
        }
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"]},
            routes,
            [({"data": []}, 200), (valid_payload, 200)],
        ) as (_, downstream):
            response = await embeddings.create_embeddings(request)

        await _run_response(request, response)
        assert response.status_code == 200
        assert downstream.await_count == 2
        event = services.accounting_service.commit.await_args.args[1]
        assert event.provider == "provider-b"
        assert event.model == "model-b"
        services.accounting_service.commit.assert_awaited_once()
        services.accounting_service.release.assert_not_awaited()
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_rerank_fallback_on_invalid_route_response() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/rerank")
        _install_successful_commit(services.accounting_service)
        routes = [
            _route("provider-a", "model-a"),
            _route("provider-b", "model-b"),
        ]
        invalid_payload = {
            "results": [{"index": 0, "relevance_score": "bad"}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2, "cost": 0},
        }
        valid_payload = {
            "results": [{"index": 0, "relevance_score": 0.9}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2, "cost": 0},
        }
        with _endpoint_dependencies(
            {
                "model": "gateway-rerank",
                "query": "query",
                "documents": ["document"],
            },
            routes,
            [(invalid_payload, 200), (valid_payload, 200)],
        ) as (_, downstream):
            response = await embeddings.create_rerank(request)

        await _run_response(request, response)
        assert response.status_code == 200
        assert downstream.await_count == 2
        calls = services.fallback_events_db.insert_event.call_args_list
        assert [call.kwargs["cost_usd"] for call in calls] == [0, None]
        event = services.accounting_service.commit.await_args.args[1]
        assert event.provider == "provider-b"
        assert event.model == "model-b"
        services.accounting_service.commit.assert_awaited_once()
        services.accounting_service.release.assert_not_awaited()
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_rerank_final_invalid_response_records_its_cost() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/rerank")
        payload = {
            "results": [{"index": 0, "relevance_score": "bad"}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2, "cost": 0.1},
        }
        with _endpoint_dependencies(
            {"model": "gateway-rerank", "query": "query", "documents": ["document"]},
            [_route()], [(payload, 200)],
        ):
            with pytest.raises(HTTPException):
                await embeddings.create_rerank(request)
        assert services.fallback_events_db.insert_event.call_args.kwargs["cost_usd"] == 0.1
        services.accounting_service.commit.assert_not_awaited()

    run_async(scenario())


@pytest.mark.parametrize("upstream_status", [400, 401, 403, 404, 413, 422, 429, 500, 502, 503])
def test_rerank_fallback_on_downstream_http_error(upstream_status: int) -> None:
    async def scenario() -> None:
        request, services = _request("/v1/rerank")
        _install_successful_commit(services.accounting_service)
        routes = [
            _route("provider-a", "model-a"),
            _route("provider-b", "model-b"),
        ]
        valid_payload = {
            "results": [{"index": 0, "relevance_score": 0.9}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2, "cost": 0},
        }
        with _endpoint_dependencies(
            {
                "model": "gateway-rerank",
                "query": "query",
                "documents": ["document"],
            },
            routes,
            [DownstreamHTTPException(upstream_status), (valid_payload, 200)],
        ) as (_, downstream):
            response = await embeddings.create_rerank(request)

        await _run_response(request, response)
        assert response.status_code == 200
        assert downstream.await_count == 2
        event = services.accounting_service.commit.await_args.args[1]
        assert event.provider == "provider-b"
        assert event.model == "model-b"
        services.accounting_service.commit.assert_awaited_once()
        services.accounting_service.release.assert_not_awaited()
        _assert_no_legacy_writes(services)
        _assert_route_switch(services, "rerank")

    run_async(scenario())


def _assert_route_switch(services, operation: str) -> None:
    calls = services.fallback_events_db.insert_event.call_args_list
    assert len(calls) == 2
    failed, rescued = calls[0].kwargs, calls[1].kwargs
    assert failed["success"] is False
    assert failed["provider"] == "provider-a"
    assert failed["model"] == "model-a"
    assert failed["attempt_number"] == 1
    assert failed["operation"] == operation
    assert failed["request_id"] == "request-1"
    assert rescued["success"] is True
    assert rescued["provider"] == "provider-b"
    assert rescued["model"] == "model-b"
    assert rescued["attempt_number"] == 2
    assert rescued["operation"] == operation


def test_embeddings_missing_accounting_context_fails_closed() -> None:
    async def scenario() -> None:
        request, services = _request(
            "/v1/embeddings",
            include_accounting_context=False,
        )
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"]},
            [_route()],
            ({"usage": {"prompt_tokens": 1, "total_tokens": 1, "cost": 0}}, 200),
        ) as (_, downstream):
            response = await embeddings.create_embeddings(request)

        await _run_response(request, response)
        assert response.status_code == 503
        assert _response_json(response)["error"]["code"] == "accounting_unavailable"
        downstream.assert_not_awaited()
        services.accounting_service.commit.assert_not_awaited()
        services.accounting_service.release.assert_not_awaited()
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_embeddings_stream_commits_actual_usage_before_done_frame() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/embeddings")
        yielded: list[bytes] = []

        def before_commit(_event) -> None:
            assert b"[DONE]" not in b"".join(yielded)

        _install_successful_commit(
            services.accounting_service,
            before_return=before_commit,
        )
        source_chunks = [
            b'data: {"data":[{"embedding":[0.1]}]}\n\n',
            b'data: {"usage":{"prompt_tokens":2,"total_tokens":2,"cost":0}}\n\n',
            b"data: [DO",
            b"NE]\n\n",
        ]

        async def source() -> AsyncIterator[bytes]:
            for chunk in source_chunks:
                yield chunk

        downstream = StreamingResponse(source(), media_type="text/event-stream")
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"], "stream": True},
            [_route()],
            downstream,
        ):
            response = await embeddings.create_embeddings(request)

        assert isinstance(response, StreamingResponse)
        assert response is downstream

        def before_send(message: dict[str, object]) -> None:
            if message.get("type") == "http.response.body":
                yielded.append(bytes(message.get("body", b"")))

        messages = await _run_response(
            request,
            response,
            before_send=before_send,
        )

        assert _body_bytes(messages) == b"".join(source_chunks)
        event = services.accounting_service.commit.await_args.args[1]
        assert event.provider == "provider-a"
        assert event.model == "model-a"
        assert event.usage.prompt_tokens == 2
        assert event.cost_source is CostSource.UPSTREAM
        services.accounting_service.commit.assert_awaited_once()
        services.accounting_service.release.assert_not_awaited()
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_embeddings_stream_eof_without_done_releases_and_closes_transport() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/embeddings")

        async def source() -> AsyncIterator[bytes]:
            yield b'data: {"usage":{"prompt_tokens":2,"total_tokens":2,"cost":0}}\n\n'
            yield b"partial"

        downstream = StreamingResponse(source(), media_type="text/event-stream")
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"], "stream": True},
            [_route()],
            downstream,
        ):
            response = await embeddings.create_embeddings(request)

        assert isinstance(response, StreamingResponse)
        with pytest.raises(RuntimeError):
            await _run_response(request, response)

        services.accounting_service.commit.assert_not_awaited()
        services.accounting_service.release.assert_awaited_once()
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_embeddings_stream_non_finite_json_returns_protocol_error() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/embeddings")

        async def source() -> AsyncIterator[bytes]:
            yield (
                b'data: {"usage":{"prompt_tokens":2,"total_tokens":2,'
                b'"cost":0},"value":NaN}\n\n'
            )
            yield b"data: [DONE]\n\n"

        downstream = StreamingResponse(source(), media_type="text/event-stream")
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"], "stream": True},
            [_route()],
            downstream,
        ):
            response = await embeddings.create_embeddings(request)

        messages = await _run_response(request, response)

        response_start = next(
            message
            for message in messages
            if message["type"] == "http.response.start"
        )
        assert response_start["status"] == 502
        assert json.loads(_body_bytes(messages))["error"]["code"] == (
            "upstream_protocol_error"
        )
        services.accounting_service.commit.assert_not_awaited()
        services.accounting_service.release.assert_awaited_once()
        _assert_no_legacy_writes(services)

    run_async(scenario())


def test_embeddings_stream_disconnect_before_iteration_releases_without_charge() -> None:
    async def scenario() -> None:
        request, services = _request("/v1/embeddings")

        async def source() -> AsyncIterator[bytes]:
            yield b'data: {"usage":{"prompt_tokens":2,"total_tokens":2,"cost":0}}\n\n'
            yield b"data: [DONE]\n\n"

        downstream = StreamingResponse(source(), media_type="text/event-stream")
        with _endpoint_dependencies(
            {"model": "gateway-model", "input": ["hello"], "stream": True},
            [_route()],
            downstream,
        ):
            response = await embeddings.create_embeddings(request)

        assert isinstance(response, StreamingResponse)
        never_sent = asyncio.Event()

        async def receive() -> dict[str, object]:
            return {"type": "http.disconnect"}

        async def send(_message: dict[str, object]) -> None:
            await never_sent.wait()

        async def app(scope, app_receive, app_send) -> None:
            await response(scope, app_receive, app_send)

        scope = {
            **request.scope,
            "asgi": {"version": "3.0", "spec_version": "2.3"},
        }
        await ResponseObservationMiddleware(app)(scope, receive, send)

        services.accounting_service.commit.assert_not_awaited()
        services.accounting_service.release.assert_awaited_once()
        _assert_no_legacy_writes(services)

    run_async(scenario())
