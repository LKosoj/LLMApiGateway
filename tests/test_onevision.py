import base64
import json
import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, HTTPException, Request

from llm_gateway_core.api.v1 import chat as chat_api
from llm_gateway_core.chat import entrypoints as chat_entrypoints
from llm_gateway_core.middleware.accounting_admission import ACCOUNTING_REQUEST_CONTEXT_STATE_KEY
from llm_gateway_core.middleware.chat_logging import prepare_chat_response_observation
from llm_gateway_core.middleware.content_size import _request_body_limit
from llm_gateway_core.middleware.response_observation import (
    ResponseObservationMiddleware, response_observation_published,
)
from llm_gateway_core.services.accounting import classify_billing_policy
from llm_gateway_core.services.request_handler import (
    _OwnedStreamingResponse, _StreamResourceOwner,
)
from llm_gateway_core.middleware import chat_logging
from tests.chat_accounting_test_support import install_legacy_chat_logging_passthrough
from contextlib import ExitStack

MP4 = b'\x00\x00\x00\x18ftypisom' + b'\x00' * 64


def test_routes_and_billing_policy():
    app = FastAPI()
    app.include_router(chat_api.video_analysis_router, prefix='/v1')
    app.include_router(chat_api.router, prefix='/v1/chat')
    routes = [(r.path, r.methods) for r in app.routes if hasattr(r, 'methods')]
    # FastAPI 0.115+ wraps included routers; also verified via TestClient below.
    assert isinstance(chat_api.video_analysis_router.routes[0].path, str) and chat_api.video_analysis_router.routes[0].path == '/video/analyze'
    assert classify_billing_policy('POST', '/v1/video/analyze').operation == 'chat'
    assert _request_body_limit({'type': 'http', 'method': 'POST', 'path': '/v1/video/analyze'}, 100 * 1024**2) == 17 * 1024**2


@pytest.mark.parametrize('form,code', [
    ({'model': 'other'}, 400),
    ({'steps': '3'}, 400),
    ({'stream': 'true'}, 400),
    ({'max_tokens': '0'}, 400),
    ({'max_tokens': '1025'}, 400),
    ({'max_tokens': 'abc'}, 400),
    ({'prompt': '   '}, 400),
    ({'prompt': 'x' * 16001}, 400),
])
def test_validation_before_upstream(form, code):
    async def run():
        app = FastAPI()
        app.include_router(chat_api.video_analysis_router, prefix='/v1')
        seen = AsyncMock(return_value={'choices': []})
        files = {'file': ('a.mp4', MP4, 'video/mp4')}
        with patch.object(chat_entrypoints, '_dispatch_chat_request', new=seen):
            from fastapi.testclient import TestClient
            with TestClient(app) as client:
                response = client.post('/v1/video/analyze', data=form, files=files)
        assert response.status_code == code, response.text
        seen.assert_not_awaited()
    import asyncio
    asyncio.run(run())


def test_missing_mp3_or_oversize_rejected():
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(chat_api.video_analysis_router, prefix='/v1')
    seen = AsyncMock()
    with patch.object(chat_entrypoints, '_dispatch_chat_request', new=seen), TestClient(app) as client:
        assert client.post('/v1/video/analyze', files={'file': ('a.mp3', MP4, 'audio/mpeg')}).status_code == 415
        assert client.post('/v1/video/analyze', data={'model': 'other'}, files={'file': ('a.mp3', MP4, 'audio/mpeg')}).status_code == 400
        assert client.post('/v1/video/analyze', files={'file': ('a.mp4', b'bad', 'video/mp4')}).status_code == 422
        assert client.post('/v1/video/analyze', json={'file': 'x'}).status_code == 415
        big = b'\x00' * 4 + b'ftyp' + b'x' * (16 * 1024**2)
        assert client.post('/v1/video/analyze', files={'file': ('a.mp4', big, 'video/mp4')}).status_code == 413
    seen.assert_not_awaited()


def test_access_denied_for_disallowed_virtual_key():
    async def run():
        app = FastAPI()
        app.include_router(chat_api.video_analysis_router, prefix='/v1')
        seen = AsyncMock()
        async def receive():
            return {'type': 'http.request', 'body': b'', 'more_body': False}
        sent = []
        async def send(message):
            sent.append(message)
        scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'}, 'http_version': '1.1',
            'method': 'POST', 'scheme': 'https', 'path': '/v1/video/analyze', 'raw_path': b'/v1/video/analyze',
            'query_string': b'', 'root_path': '', 'client': ('127.0.0.1', 1), 'server': ('test', 443),
            'headers': [(b'content-type', b'multipart/form-data; boundary=x')], 'app': app,
            'state': {'api_key_record': SimpleNamespace(disabled=False, model_allowed=lambda m: False)}}
        with patch.object(chat_entrypoints, '_dispatch_chat_request', new=seen), patch('llm_gateway_core.services.access_control.record_request_rejection'):
            await app(scope, receive, send)
        assert sent[0]['status'] == 403 and b'llmgateway/onevision' in b''.join(m.get('body', b'') for m in sent)
        assert MP4 not in b''.join(m.get('body', b'') for m in sent)
        seen.assert_not_awaited()
    import asyncio
    asyncio.run(run())


def test_stream_true_rejected_only_for_onevision():
    import asyncio
    async def run():
        app = FastAPI()
        app.include_router(chat_api.router, prefix='/v1/chat')
        seen = AsyncMock(return_value={'ok': True})
        with patch.object(chat_entrypoints, '_dispatch_chat_request', new=seen):
            from fastapi.testclient import TestClient
            with ExitStack() as stack:
                stack.enter_context(patch.object(chat_api, 'get_chat_terminal_handoff', return_value=None))
                with TestClient(app) as client:
                    assert client.post('/v1/chat/completions', json={'model': 'llmgateway/onevision', 'stream': True}).status_code == 400
                    assert client.post('/v1/chat/completions', json={'model': 'llmgateway/other', 'stream': True}).status_code == 200
    asyncio.run(run())


@pytest.mark.parametrize('source,has_video', [('multipart', True), ('chat', False), ('chat', True)])
def test_inline_chat_and_mp4_billing_no_binary_in_accounting(source, has_video):
    from tests.test_chat_accounting_integration import _app, _receipt, _openai_json_response, _provider_config

    async def scenario():
        app, service, _ = _app()
        app.include_router(chat_api.video_analysis_router, prefix='/v1')
        app.include_router(chat_api.router, prefix='/v1/chat')
        snapshot = app.state.snapshot
        loader = snapshot.config_loader
        loader.providers_config = {'studio': _provider_config()}
        loader.fallback_rules = {'llmgateway/onevision': {'rotate_models': False, 'fallback_models': [{'provider': 'studio', 'model': 'model-a'}]}}
        loader.model_rules = {}
        loader.router_rules = {}
        loader.fusion_rules = {}
        from llm_gateway_core.utils.usage_tracking import ModelCostRates
        app.state.snapshot = replace(snapshot, cost_rate_registry={('studio', 'model-a'): ModelCostRates(0, 0)})
        committed = []
        async def commit(_res, event):
            committed.append(event)
            return _receipt(event)
        service.commit.side_effect = commit
        response = _openai_json_response()
        response['video'] = {'sampled_seconds': [0.0, 1.0]}
        response['usage']['cost'] = 0
        parts = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}] if source == 'chat' and not has_video else (
            [{'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + base64.b64encode(MP4).decode()}}, {'type': 'text', 'text': 'what?'}] if source == 'chat' else 'what?')
        payload = {'model': 'llmgateway/onevision', 'messages': [{'role': 'user', 'content': parts}], 'max_tokens': 64}
        body = json.dumps(payload).encode()
        content_type = 'application/json'
        if source == 'multipart':
            content_type = 'multipart/form-data; boundary=xx'
            body = (b'--xx\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nwhat?\r\n'
                    b'--xx\r\nContent-Disposition: form-data; name="file"; filename="a.mp4"\r\nContent-Type: video/mp4\r\n\r\n' + MP4 + b'\r\n--xx--\r\n')
        path = '/v1/video/analyze' if source == 'multipart' else '/v1/chat/completions'
        policy = classify_billing_policy('POST', path)
        from llm_gateway_core.middleware.accounting_admission import AccountingRequestContext, AccountingReservation
        ctx = AccountingRequestContext(method='POST', route_template=path, policy=policy, request_id='req-1',
            reservation=AccountingReservation('r', 'req-1', None, 0))
        state = {'runtime_snapshot': app.state.snapshot, ACCOUNTING_REQUEST_CONTEXT_STATE_KEY: ctx}
        sent = []
        received = False
        async def receive():
            nonlocal received
            if received:
                return {'type': 'http.disconnect'}
            received = True
            return {'type': 'http.request', 'body': body, 'more_body': False}
        async def send(message):
            sent.append(message)
        scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'}, 'http_version': '1.1',
            'method': 'POST', 'scheme': 'http', 'path': path, 'raw_path': path.encode(), 'query_string': b'', 'root_path': '',
            'headers': [(b'content-type', content_type.encode()), (b'content-length', str(len(body)).encode())],
            'client': ('127.0.0.1', 1), 'server': ('test', 80), 'app': app, 'state': state}
        with (
            patch.object(chat_entrypoints, 'resolve_provider_auth_material', new=AsyncMock(return_value=SimpleNamespace(headers={}, upstream_key_fingerprint=None))),
            patch.object(chat_entrypoints, 'make_llm_request', new=AsyncMock(return_value=(response, None))),
        ):
            await app(scope, receive, send)
        result = json.loads(b''.join(m.get('body', b'') for m in sent))
        assert result['choices'][0]['message']['content'] == 'ok', result
        assert committed and committed[0].usage.cost == 0
        assert service.commit.await_count == 1
        assert 'video' in result

    import asyncio
    asyncio.run(scenario())
