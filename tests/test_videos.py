import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, UTC
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from llm_gateway_core.api.v1 import videos
from llm_gateway_core.api.v1.models import _add_gateway_operation_models
from llm_gateway_core.api.v1.rules_editor import (
    _build_structured_operation_rules_response,
    _serialize_structured_operation_rules,
)
from llm_gateway_core.api.v1.video_adapters import (
    HAPPYWAN_MODEL, STUDIO_H3_MODEL, UPSCALER_MODEL, VideoRequest, build_video_payload, video_cost,
)
from llm_gateway_core.config.loader import ConfigLoader, ProviderDetails
from llm_gateway_core.config.schemas import ModelsOperationConfig
from llm_gateway_core.db.api_keys_db import ApiKeysDB
from llm_gateway_core.db.video_jobs_db import VideoJobsDB
from llm_gateway_core.db.tokens_usage_db import TokensUsageDB
from llm_gateway_core.middleware.accounting_admission import (
    ACCOUNTING_REQUEST_CONTEXT_STATE_KEY,
    AccountingRequestContext,
)
from llm_gateway_core.middleware.response_observation import ResponseObservationMiddleware
from llm_gateway_core.services.accounting import (
    AccountingReceipt, AccountingReservation, CostSource, ProjectionStatus, SourceStatus,
    classify_billing_policy,
)
from llm_gateway_core.services.request_handler import OperationDispatcher
from llm_gateway_core.utils.usage_tracking import build_model_cost_rate_registry
from tests.runtime_test_support import make_app_services, make_runtime_snapshot


MODEL = 'llmgateway/wan3.0'
ROUTES = [
    dict(provider='bettertoken', model='wan3.0-video', target_path='/videos', request_format='bettertoken_videos'),
    dict(provider='routerai', model='alibaba/wan-3.0', target_path='/videos', request_format='routerai_videos'),
]
RULES = {'videos_generations': {MODEL: {'routes': ROUTES}}}
BODY = dict(model=MODEL, prompt='A bird flies', duration=5, resolution='720p')
MISCHIEF = 'llmgateway/mischief-1'
FIRST_FRAME = {
    'type': 'image_url', 'image_url': {'url': 'https://example.com/frame.jpg'}, 'frame_type': 'first_frame',
}
MISCHIEF_BODY = dict(model=MISCHIEF, prompt='A bird flies', duration=3, frame_images=[FIRST_FRAME])
MISCHIEF_ROUTES = [
    dict(provider='routerai', model='tbc/mischief-1', target_path='/videos', request_format='routerai_videos'),
]
UPSCALER_ROUTES = [
    dict(provider='studio', model='realesrgan-general-x4v3', target_path='/upscales', request_format='upscaler_videos'),
]
UPSCALER_RULES = {'videos_generations': {UPSCALER_MODEL: {'routes': UPSCALER_ROUTES}}}


@asynccontextmanager
async def video_client(tmp_path, handler, *, key_id=7, rules=RULES):
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    providers = {
        name: ProviderDetails(baseUrl=f'https://{name}.example/v1', apikey='test-key')
        for name in ('bettertoken', 'routerai', 'studio')
    }
    providers["routerai"] = ProviderDetails(
        baseUrl="https://routerai.example/v1", apikey="test-key",
        usage_cost_currency="RUB", usage_cost_units_per_usd=80,
    )
    loader = SimpleNamespace(providers_config=providers, operation_rules=rules)
    dispatcher = OperationDispatcher(providers, rules, upstream)
    snapshot = make_runtime_snapshot(
        config_loader=loader, operation_dispatcher=dispatcher,
        cost_rate_registry=build_model_cost_rate_registry(providers),
    )
    store = VideoJobsDB(tmp_path / 'videos.db')
    services = make_app_services(http_client=upstream, video_jobs_db=store)
    events = []

    async def commit(_reservation, event):
        events.append(event)
        return AccountingReceipt(
            source_status=SourceStatus.ACCEPTED, projection_status=ProjectionStatus.APPLIED,
            event_id=event.event_id, billing_fingerprint=event.billing_fingerprint, usage_row_id=1,
            response_cost_usd=event.usage.cost,
            native_costs=event.usage.native_costs,
            publish_cost_header=not event.usage.native_costs,
        )
    services.accounting_service.commit.side_effect = commit
    app = FastAPI()
    app.state.services = services
    app.include_router(videos.router, prefix='/v1')
    app.add_middleware(ResponseObservationMiddleware)

    class StateMiddleware:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            request_id = uuid4().hex
            state = scope.setdefault('state', {})
            state.update(runtime_snapshot=snapshot, api_key_id=key_id, llmgateway_request_id=request_id)
            route = ('/v1/videos' if scope['method'] == 'POST' else
                     '/v1/videos/{job_id}/content' if scope['path'].endswith('/content') else '/v1/videos/{job_id}')
            policy = classify_billing_policy(scope['method'], route)
            if policy is not None:
                state[ACCOUNTING_REQUEST_CONTEXT_STATE_KEY] = AccountingRequestContext(
                    method=scope['method'], route_template=route, policy=policy, request_id=request_id,
                    reservation=AccountingReservation(
                        reservation_id=request_id, request_id=request_id, api_key_id=key_id, reserved_usd=5,
                    ),
                )
            await self.app(scope, receive, send)
    app.add_middleware(StateMiddleware)
    async with upstream, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://gateway') as client:
        yield client, services, events


def test_bettertoken_reference_translation():
    body = VideoRequest(**BODY, input_references=[
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}},
        {'type': 'video_url', 'video_url': {'url': 'https://example.com/a.mp4'}},
        {'type': 'audio_url', 'audio_url': {'url': 'https://example.com/a.mp3'}},
    ], generate_audio=False, seed=42)
    payload = build_video_payload(body, 'wan3.0-video', 'bettertoken_videos')
    assert payload['operation'] == 'reference_to_video'
    assert payload['duration'] == {'mode': 'fixed', 'seconds': 5}
    assert payload['output'] == {'format': 'mp4', 'resolution': '720p'}
    assert payload['audio'] == {'mode': 'off'}
    assert payload['seed'] == 42
    assert [item['role'] for item in payload['media']] == ['reference_image', 'reference_video', 'reference_audio']
    assert payload['media'][0]['source'].startswith('data:')
    direct = build_video_payload(body, 'alibaba/wan-3.0', 'routerai_videos')
    assert direct['input_references'][1]['video_url']['url'] == 'https://example.com/a.mp4'


@pytest.mark.parametrize('extend', [False, True])
def test_video_prompt_expansion_option_reaches_bettertoken(tmp_path, extend):
    async def scenario():
        def handler(request):
            payload = json.loads(request.content)
            assert payload['provider_options'] == {'alibaba': {'prompt_extend': extend}}
            return httpx.Response(200, json={'id': 'upstream-option', 'status': 'queued'})
        async with video_client(tmp_path, handler) as (client, _, _):
            response = await client.post('/v1/videos', json={
                **BODY, 'provider_options': {'alibaba': {'prompt_extend': extend}}})
            assert response.status_code == 200, response.text
    asyncio.run(scenario())


def test_video_prompt_expansion_requires_boolean():
    with pytest.raises(ValidationError) as error:
        VideoRequest(**BODY, provider_options={'alibaba': {'prompt_extend': 'false'}})
    assert error.value.errors()[0]['loc'] == ('provider_options', 'alibaba', 'prompt_extend')


def test_first_frame_translation_and_validation():
    frame = {'type': 'image_url', 'image_url': {'url': 'https://example.com/frame.jpg'}, 'frame_type': 'first_frame'}
    payload = build_video_payload(VideoRequest(**BODY, frame_images=[frame]), 'wan3.0-video', 'bettertoken_videos')
    assert payload['operation'] == 'image_to_video'
    assert payload['media'][0]['role'] == 'first_frame'
    mixed = VideoRequest(**BODY, frame_images=[frame], input_references=[{**frame, 'frame_type': None}])
    translated = build_video_payload(mixed, 'wan3.0-video', 'bettertoken_videos')
    assert [media['role'] for media in translated['media']] == ['first_frame', 'reference_image']
    with pytest.raises(ValidationError):
        VideoRequest(**BODY, frame_images=[frame, frame])
    with pytest.raises(ValidationError):
        VideoRequest(**{**BODY, 'duration': True})


@pytest.mark.parametrize('duration', [3, 5])
def test_mischief_creates_polls_and_downloads_through_routerai(tmp_path, duration):
    rules = ConfigLoader()._build_operation_config({
        'videos_generations': [{'gateway_model_name': MISCHIEF, 'routes': MISCHIEF_ROUTES}],
    })
    models = {}
    _add_gateway_operation_models(models, rules)
    assert models[MISCHIEF]['type'] == 'video'
    assert models[MISCHIEF]['architecture'] == {
        'input_modalities': ['text', 'image'], 'output_modalities': ['video'],
    }

    async def scenario():
        def handler(request):
            assert request.url.host == 'routerai.example'
            if request.method == 'POST':
                assert request.url.path == '/v1/videos'
                assert json.loads(request.content) == {
                    **MISCHIEF_BODY, 'model': 'tbc/mischief-1', 'duration': duration,
                    'resolution': '480p', 'aspect_ratio': '16:9',
                }
                return httpx.Response(202, json={'id': 'mischief-job', 'status': 'pending'})
            if request.url.path == '/v1/videos/mischief-job':
                return httpx.Response(200, json={'id': 'mischief-job', 'status': 'completed'})
            assert request.url.path == '/v1/videos/mischief-job/content'
            return httpx.Response(200, content=b'video-bytes', headers={'content-type': 'video/mp4'})

        async with video_client(tmp_path, handler, rules=rules) as (client, _, _):
            created = await client.post('/v1/videos', json={**MISCHIEF_BODY, 'duration': duration})
            assert created.status_code == 202, created.text
            task = created.json()
            assert task['model'] == MISCHIEF
            status = await client.get(task['polling_url'])
            assert status.json()['status'] == 'completed'
            content = await client.get(task['content_url'])
            assert content.headers['content-type'] == 'video/mp4'
            assert content.content == b'video-bytes'

    asyncio.run(scenario())


@pytest.mark.parametrize('override', [
    {'duration': None},
    {'duration': 4},
    {'prompt': ' '},
    {'frame_images': []},
    {'frame_images': [{**FIRST_FRAME, 'frame_type': 'last_frame'}]},
    {'frame_images': [FIRST_FRAME, {**FIRST_FRAME, 'frame_type': 'last_frame'}]},
    {'input_references': [{'type': 'video_url', 'video_url': {'url': 'https://example.com/reference.mp4'}}]},
])
def test_mischief_rejects_invalid_inputs(tmp_path, override):
    async def scenario():
        def handler(_request):
            pytest.fail('Invalid requests must not reach the provider')

        rules = {'videos_generations': {MISCHIEF: {'routes': MISCHIEF_ROUTES}}}
        async with video_client(tmp_path, handler, rules=rules) as (client, _, _):
            response = await client.post('/v1/videos', json={**MISCHIEF_BODY, **override})
            assert response.status_code == 422, response.text

    asyncio.run(scenario())


@pytest.mark.parametrize('refusal', [400, 401, 402, 403, 404, 413, 415, 422])
def test_fallback_pins_provider_across_restart(tmp_path, refusal):
    async def scenario():
        calls = []
        def handler(request):
            calls.append(request)
            if request.method == 'POST' and request.url.host == 'bettertoken.example':
                return httpx.Response(refusal, json={'error': 'refused'})
            if request.method == 'POST':
                assert json.loads(request.content)['model'] == 'alibaba/wan-3.0'
                return httpx.Response(200, json={'id': 'upstream-1', 'status': 'queued', 'polling_url': 'upstream'})
            if request.url.path.endswith('/content'):
                return httpx.Response(200, content=b'video-bytes', headers={'content-type': 'video/mp4'})
            return httpx.Response(200, json={'id': 'upstream-1', 'status': 'failed', 'error': {'message': 'generation failed'}})
        async with video_client(tmp_path, handler) as (client, _, events):
            created = await client.post('/v1/videos', json=BODY)
            assert created.status_code == 200, created.text
            task = created.json()
            assert task['polling_url'] == f"/v1/videos/{task['id']}"
            assert task['model'] == MODEL
            assert events == []
        async with video_client(tmp_path, handler) as (client, _, events):
            status = await client.get(task['polling_url'])
            assert status.json()['status'] == 'failed'
            content = await client.get(task['content_url'])
            assert content.status_code == 409
            assert events == []
        assert [r.url.host for r in calls] == ['bettertoken.example', 'routerai.example', 'routerai.example', 'routerai.example']
    asyncio.run(scenario())



def test_status_hides_provider_download_links(tmp_path):
    # Ссылки провайдера требуют его ключа: клиент шлюза качает только через content_url.
    async def scenario():
        def handler(request):
            if request.method == 'POST':
                return httpx.Response(200, json={'id': 'upstream-1', 'status': 'queued'})
            return httpx.Response(200, json={'id': 'upstream-1', 'status': 'completed',
                                             'unsigned_urls': ['https://routerai.example/v1/videos/upstream-1/content']})
        async with video_client(tmp_path, handler) as (client, _, _):
            task = (await client.post('/v1/videos', json=BODY)).json()
            status = (await client.get(task['polling_url'])).json()
            assert 'unsigned_urls' not in status
            assert status['content_url'] == f"/v1/videos/{task['id']}/content"
    asyncio.run(scenario())

@pytest.mark.parametrize('failure', [409, 429, 500, 502, 503, 'timeout', 'bad_json', 'no_id', 'error_with_id'])
def test_uncertain_create_never_falls_back(tmp_path, failure):
    async def scenario():
        calls = []
        def handler(request):
            calls.append(request)
            if failure == 'timeout':
                raise httpx.ReadTimeout('timeout', request=request)
            if failure == 'bad_json':
                return httpx.Response(200, content=b'not-json')
            if failure == 'no_id':
                return httpx.Response(200, json={'status': 'queued'})
            if failure == 'error_with_id':
                return httpx.Response(400, json={'id': 'accepted', 'status': 'failed'})
            return httpx.Response(failure, json={'error': 'uncertain'})
        async with video_client(tmp_path, handler) as (client, services, events):
            result = await client.post('/v1/videos', json=BODY)
            assert result.status_code >= 400
            assert len(calls) == 1
            assert events == []
            services.accounting_service.release.assert_awaited_once()
    asyncio.run(scenario())


@pytest.mark.parametrize('shape', ['nested', 'top_level', 'string', 'text', 'long'])
def test_creation_errors_record_provider_diagnostics(tmp_path, shape):
    async def scenario():
        def handler(request):
            provider = request.url.host.split('.')[0]
            code = f'{provider}_invalid_media'
            message = f'{provider}: reference image is unavailable'
            if shape in ('nested', 'long'):
                if shape == 'long':
                    message += 'x' * 1000
                return httpx.Response(422, json={'error': {'code': code, 'message': message}})
            if shape == 'top_level':
                return httpx.Response(422, json={'code': code, 'message': message})
            if shape == 'string':
                return httpx.Response(422, json={'error': message})
            return httpx.Response(422, text=message)

        async with video_client(tmp_path, handler) as (client, services, _events):
            insert = services.fallback_events_db.insert_event
            response = await client.post('/v1/videos', json=BODY)
            assert response.status_code == 422
            assert response.json()['detail'] == 'Video provider could not create the task'
            assert insert.call_count == 2
            for call, provider in zip(insert.call_args_list, ('bettertoken', 'routerai')):
                event = call.kwargs
                assert event['provider'] == provider
                assert event['success'] is False
                assert 'HTTP 422' in event['error_message']
                assert f'{provider}: reference image is unavailable' in event['error_message']
                if shape in ('nested', 'top_level', 'long'):
                    assert f'code={provider}_invalid_media' in event['error_message']
                if shape == 'long':
                    assert len(event['error_message']) == 500
    asyncio.run(scenario())


@pytest.mark.parametrize('completed_on_create', [False, True])
def test_routerai_video_returns_ruble_billing_with_converted_usd_cost(tmp_path, completed_on_create, monkeypatch):
    monkeypatch.setenv('GATEWAY_DB_DIR', str(tmp_path))
    keys = ApiKeysDB()
    key = keys.create(name='Currency test', budget_usd=1)
    completed = {
        'id': 'routerai-job', 'status': 'completed', 'usage': {'cost': 2.67, 'duration': 5},
    }

    async def scenario():
        def handler(request):
            if request.url.host == 'bettertoken.example':
                return httpx.Response(422, json={'error': 'refused'})
            if request.url.path.endswith('/content'):
                return httpx.Response(200, content=b'video', headers={
                    'content-type': 'video/mp4', 'x-cost-usd': '2.67',
                })
            if request.method == 'POST' and not completed_on_create:
                return httpx.Response(202, json={'id': 'routerai-job', 'status': 'pending', 'usage': {'cost': 0}})
            return httpx.Response(200, json=completed)

        async with video_client(tmp_path, handler, key_id=key.id) as (client, services, events):
            created = await client.post('/v1/videos', json=BODY)
            task = created.json()
            assert 'x-cost-usd' not in created.headers
            if completed_on_create:
                responses = [created]
            else:
                assert created.status_code == 202
                assert 'billing' not in task
                assert task['usage']['cost'] is None
                # Jobs observed before the fix can have an incorrectly frozen USD amount.
                await services.video_jobs_db.freeze_billing(task['id'], {'usage': {'cost': 9.99}})
                responses = []

            responses.append(await client.get(task['polling_url']))
            for response in responses:
                assert response.status_code == 200
                assert response.json()['billing'] == {'currency': 'RUB', 'net_amount': 2.67, 'status': 'settled'}
                assert response.json()['usage'] == {'duration': 5, 'cost': 0.033375}
                assert 'x-cost-usd' not in response.headers
            content = await client.get(task['content_url'])
            assert content.content == b'video'
            assert 'x-cost-usd' not in content.headers
            if completed_on_create:
                assert [event.usage.cost for event in events] == [0.033375, 0.033375, 0.033375]
                assert events[0].billing_fingerprint == events[1].billing_fingerprint
                usage_db = TokensUsageDB('native-video-usage.db')
                accepted = usage_db.accept_accounting_event(events[0])
                assert accepted.stored_event.event.usage.native_costs == (('RUB', 2.67),)
                assert keys.apply_spend_event(accepted.stored_event, datetime.now(UTC)) is ProjectionStatus.APPLIED
                assert keys.get_by_id(key.id).spent_usd == 0.033375
                assert usage_db.accept_accounting_event(events[1]).status == SourceStatus.DUPLICATE
                assert (await usage_db.get_latest_usage_records())[0]['native_costs'] == {'RUB': 2.67}
            else:
                assert events == []
                assert services.accounting_service.release.await_count == 3

    asyncio.run(scenario())


def test_bettertoken_job_billing_and_idempotent_creation(tmp_path, monkeypatch):
    monkeypatch.setenv('GATEWAY_DB_DIR', str(tmp_path))
    usage_db = TokensUsageDB('video-usage.db')
    async def scenario():
        calls = []
        settled = {'id': 'bt-1', 'status': 'completed', 'delivery_status': 'ready',
                   'billing': {'currency': 'USD', 'net_amount': '0.47'}}
        def handler(request):
            calls.append(request)
            if request.method == 'POST':
                assert request.headers['idempotency-key'] == 'same-request'
                payload = json.loads(request.content)
                assert payload['operation'] == 'text_to_video'
                return httpx.Response(202, json={'id': 'bt-1', 'status': 'queued'})
            return httpx.Response(200, json=settled)
        async with video_client(tmp_path, handler) as (client, _, events):
            first = await client.post('/v1/videos', json=BODY, headers={'Idempotency-Key': 'same-request'})
            second = await client.post('/v1/videos', json=BODY, headers={'Idempotency-Key': 'same-request'})
            assert first.json()['id'] == second.json()['id']
            assert first.json()['usage']['cost'] is None
            poll = first.json()['polling_url']
            completed = await client.get(poll)
            assert completed.status_code == 200
            assert completed.json()['usage']['cost'] == 0.47
            assert completed.headers['x-cost-usd'] == '0.47'
            assert (await client.get(poll)).status_code == 200
            assert len(events) == 2
            assert events[0].event_id == events[1].event_id
            assert events[0].billing_fingerprint == events[1].billing_fingerprint
            assert events[0].usage.cost == 0.47
            assert events[0].provider == 'bettertoken'
            assert events[0].cost_source == CostSource.UPSTREAM
            assert usage_db.accept_accounting_event(events[0]).status == SourceStatus.ACCEPTED
            assert usage_db.accept_accounting_event(events[1]).status == SourceStatus.DUPLICATE
        # Reopening storage keeps both the provider and immutable billing identity.
        async with video_client(tmp_path, handler) as (client, _, events):
            assert (await client.get(poll)).status_code == 200
            assert events[0].usage.cost == 0.47
            assert usage_db.accept_accounting_event(events[0]).status == SourceStatus.DUPLICATE
        async with video_client(tmp_path, handler, key_id=8) as (client, _, _):
            before = len(calls)
            assert (await client.get(poll)).status_code == 404
            assert (await client.get(first.json()['content_url'])).status_code == 404
            assert len(calls) == before
    asyncio.run(scenario())


@pytest.mark.parametrize('usage', [None, {'currency': 'RUB', 'net_amount': '100'}, {'currency': 'USD', 'net_amount': None}])
def test_missing_usd_settlement_has_no_invented_charge(tmp_path, usage):
    async def scenario():
        def handler(request):
            return httpx.Response(200, json={'id': 'done', 'status': 'completed', 'billing': usage})
        async with video_client(tmp_path, handler) as (client, services, events):
            response = await client.post('/v1/videos', json=BODY)
            assert response.status_code == 200
            assert response.json()['usage']['cost'] is None
            assert events == []
            services.accounting_service.release.assert_awaited_once()
    asyncio.run(scenario())


def test_completed_task_records_generation_duration_from_creation(tmp_path):
    async def scenario():
        def handler(request):
            if request.method == 'POST':
                return httpx.Response(202, json={'id': 'bt-2', 'status': 'queued'})
            return httpx.Response(200, json={
                'id': 'bt-2', 'status': 'completed', 'billing': {'currency': 'USD', 'net_amount': '0.47'},
            })
        async with video_client(tmp_path, handler) as (client, services, events):
            task = (await client.post('/v1/videos', json=BODY)).json()
            # Pretend the provider worked on the task for 90 seconds.
            started = (datetime.now(UTC) - timedelta(seconds=90)).isoformat()
            with sqlite3.connect(services.video_jobs_db.db_path) as db:
                db.execute('UPDATE video_jobs SET created_at = ? WHERE id = ?', (started, task['id']))
            await client.get(task['polling_url'])
            [event] = events
            assert 90_000 <= event.usage.duration_ms < 100_000
    asyncio.run(scenario())


@pytest.mark.parametrize('terminal', ['completed', 'failed'])
def test_unfinished_task_is_listed_as_running_until_terminal_status(tmp_path, terminal):
    statuses = ['queued', 'in_progress', terminal]

    async def scenario():
        def handler(request):
            return httpx.Response(200, json={'id': 'job-1', 'status': statuses.pop(0)})
        async with video_client(tmp_path, handler) as (client, services, _):
            registry = services.active_requests_registry
            task = (await client.post('/v1/videos', json=BODY)).json()
            [record] = registry.list_records(api_key_id=7)
            assert record['request_id'] == f"video:{task['id']}"
            assert record['status'] == 'running'
            assert (record['operation'], record['gateway_model']) == ('video_generation', MODEL)
            assert (record['provider'], record['model']) == ('bettertoken', 'wan3.0-video')
            await client.get(task['polling_url'])
            assert len(registry.list_records()) == 1
            await client.get(task['polling_url'])
            assert registry.list_records() == []
    asyncio.run(scenario())


def test_billing_in_unexpected_currency_is_logged(tmp_path, caplog):
    async def scenario():
        def handler(request):
            return httpx.Response(200, json={
                'id': 'done', 'status': 'completed', 'billing': {'currency': 'RUB', 'net_amount': '20.58'},
            })
        async with video_client(tmp_path, handler) as (client, _, events):
            response = await client.post('/v1/videos', json=BODY)
            assert response.json()['usage']['cost'] is None
            assert events == []
    with caplog.at_level('WARNING', logger=videos.logger.name):
        asyncio.run(scenario())
    assert any(
        'bettertoken' in record.getMessage() and 'RUB' in record.getMessage() and 'USD' in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize('cost', [4, 0])
def test_video_rejects_mismatched_billing_currency_even_with_usage_cost(tmp_path, caplog, cost):
    async def scenario():
        def handler(request):
            if request.url.host == 'bettertoken.example':
                return httpx.Response(422, json={'error': 'refused'})
            return httpx.Response(200, json={
                'id': 'job', 'status': 'completed', 'usage': {'cost': cost},
                'billing': {'currency': 'USD', 'net_amount': 4, 'status': 'settled'},
            })

        async with video_client(tmp_path, handler) as (client, services, events):
            result = (await client.post('/v1/videos', json=BODY)).json()
            assert result['usage']['cost'] is None
            assert result['billing']['currency'] == 'USD'
            assert events == []
            services.accounting_service.release.assert_awaited_once()

    with caplog.at_level('WARNING', logger=videos.logger.name):
        asyncio.run(scenario())
    assert 'billed task' in caplog.text and 'USD' in caplog.text and 'RUB' in caplog.text


def test_video_normalizes_completed_for_live_jobs_download_and_accounting(tmp_path):
    async def scenario():
        def handler(request):
            if request.method == 'POST':
                return httpx.Response(202, json={'id': 'job', 'status': 'queued'})
            if request.url.path.endswith('/content'):
                return httpx.Response(200, content=b'video')
            return httpx.Response(200, json={'id': 'job', 'status': ' COMPLETED ', 'usage': {'cost': 0}})

        async with video_client(tmp_path, handler) as (client, services, events):
            task = (await client.post('/v1/videos', json=BODY)).json()
            assert len(services.active_requests_registry.list_records()) == 1
            result = (await client.get(task['polling_url'])).json()
            assert result['status'] == 'completed' and result['usage']['cost'] == 0
            assert services.active_requests_registry.list_records() == []
            job = await services.video_jobs_db.get(task['id'], 'key:7')
            assert job['status'] == 'completed'
            assert (await client.get(task['content_url'])).content == b'video'
            assert len(events) == 2
            assert events[0].billing_fingerprint == events[1].billing_fingerprint

    asyncio.run(scenario())


def test_unsettled_billing_uses_reserved_amount():
    billing = {'currency': 'RUB', 'status': 'held', 'net_amount': '0', 'reserved_amount': '21.7'}
    assert video_cost({'billing': billing}, currency='RUB') == 21.7
    settled = {**billing, 'status': 'settled', 'net_amount': '20.58'}
    assert video_cost({'billing': settled}, currency='RUB') == 20.58


def test_cost_resolver_zero_priority_and_invalid_values():
    assert video_cost({'usage': {'cost': 0}, 'billing': {'currency': 'USD', 'net_amount': '10'}}, currency='USD') == 0
    for value in (-1, float('nan'), True, 'broken'):
        with pytest.raises((ValueError, TypeError)):
            video_cost({'usage': {'cost': value}}, currency='USD')


def test_video_config_roundtrip_and_model_metadata():
    raw = {'videos_generations': [{'gateway_model_name': MODEL, 'routes': ROUTES}]}
    loader = ConfigLoader()
    loader.operation_rules = loader._build_operation_config(raw)
    assert loader.operation_rules['videos_generations'][MODEL]['routes'][0]['provider'] == 'bettertoken'
    structured = _build_structured_operation_rules_response(loader)
    assert structured['videos_generations'][0]['gateway_model_name'] == MODEL
    serialized = json.loads(_serialize_structured_operation_rules(ModelsOperationConfig.model_validate(structured)))
    assert [r['provider'] for r in serialized['videos_generations'][0]['routes']] == ['bettertoken', 'routerai']
    models = {}
    _add_gateway_operation_models(models, RULES)
    assert models[MODEL]['type'] == 'video'
    assert models[MODEL]['architecture']['output_modalities'] == ['video']


def test_video_jobs_db_creates_parent_dir_sets_pragmas_and_raises_on_missing_freeze(tmp_path):
    from contextlib import closing

    async def scenario():
        nested_path = tmp_path / 'nested' / 'dir' / 'video_jobs.db'
        db = VideoJobsDB(nested_path)
        assert nested_path.exists()
        with closing(db._connect()) as conn:
            assert conn.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
            assert conn.execute('PRAGMA synchronous').fetchone()[0] == 1
            assert conn.execute('PRAGMA busy_timeout').fetchone()[0] == 30000
        with pytest.raises(KeyError, match='missing-job'):
            await db.freeze_billing('missing-job', {'cost': 0.1})

    asyncio.run(scenario())


@pytest.mark.parametrize('resolution', ['768p', '2k'])
def test_minimax_h3_resolutions_pass_validation_and_bettertoken_payload(resolution):
    body = VideoRequest(model='llmgateway/minimax-h3', prompt='cat walking', duration=5, resolution=resolution)
    payload = build_video_payload(body, 'MiniMax-H3', 'bettertoken_videos')
    assert payload['model'] == 'MiniMax-H3'
    assert payload['output']['resolution'] == resolution
    assert 'audio' not in payload


@pytest.mark.parametrize('resolution', ['480p', '576p', '720p', '768p', '1080p', '2k'])
@pytest.mark.parametrize('duration', [4, 26])
@pytest.mark.parametrize('references', [False, True])
def test_studio_minimax_h3_duration_limits(resolution, duration, references):
    body = VideoRequest(
        model=STUDIO_H3_MODEL, prompt='cat walking', duration=duration, resolution=resolution,
        input_references=[{'type': 'image_url', 'image_url': {'url': 'https://example.com/ref.png'}}] if references else [],
    )
    payload = build_video_payload(body, 'MiniMax-H3', 'bettertoken_videos')
    assert payload['duration'] == {'mode': 'fixed', 'seconds': duration}
    assert payload['output']['resolution'] == resolution


@pytest.mark.parametrize('resolution', ['480p', '576p', '720p', '768p', '1080p', '2k'])
@pytest.mark.parametrize('duration', [3, 27])
def test_studio_minimax_h3_rejects_invalid_duration(resolution, duration):
    with pytest.raises(ValidationError, match='MiniMax-H3'):
        VideoRequest(model=STUDIO_H3_MODEL, prompt='cat walking', duration=duration, resolution=resolution)


@pytest.mark.parametrize('resolution', ['4k'])
def test_studio_minimax_h3_rejects_unsupported_resolution(resolution):
    with pytest.raises(ValidationError, match='supports resolution'):
        VideoRequest(model=STUDIO_H3_MODEL, prompt='cat walking', resolution=resolution)


@pytest.mark.parametrize('resolution', ['1080p', '2k', '4k'])
def test_upscaler_uses_video_url_and_resolution(resolution):
    body = VideoRequest(model=UPSCALER_MODEL, video_url='https://example.com/input.mp4', resolution=resolution)
    assert body.prompt is None
    assert build_video_payload(body, 'realesrgan-general-x4v3', 'upscaler_videos') == {
        'model': 'realesrgan-general-x4v3',
        'video_url': 'https://example.com/input.mp4',
        'resolution': resolution,
    }


def test_generation_video_prompt_remains_required():
    with pytest.raises(ValidationError, match='prompt is required'):
        VideoRequest(model=MODEL, duration=5)


def test_video_url_is_upscaler_only():
    with pytest.raises(ValidationError, match='video_url is supported only by the upscaler model'):
        VideoRequest(model=MODEL, prompt='A bird flies', video_url='https://example.com/input.mp4')


@pytest.mark.parametrize('override', [
    {'video_url': None},
    {'video_url': ' '},
    {'resolution': None},
    {'resolution': '720p'},
    {'resolution': '4K'},
    {'frame_images': [FIRST_FRAME]},
    {'input_references': [{'type': 'video_url', 'video_url': {'url': 'https://example.com/reference.mp4'}}]},
])
def test_upscaler_rejects_invalid_inputs(override):
    body = dict(model=UPSCALER_MODEL, video_url='https://example.com/input.mp4', resolution='4k')
    body.update(override)
    with pytest.raises(ValidationError):
        VideoRequest(**body)


def test_upscaler_route_end_to_end_zero_cost_and_content(tmp_path):
    models = {}
    _add_gateway_operation_models(models, UPSCALER_RULES)
    assert models[UPSCALER_MODEL]['type'] == 'video'

    async def scenario():
        def handler(request):
            assert request.url.host == 'studio.example'
            if request.method == 'POST':
                assert request.url.path == '/v1/upscales'
                assert json.loads(request.content) == {
                    'model': 'realesrgan-general-x4v3',
                    'video_url': 'https://example.com/input.mp4',
                    'resolution': '4k',
                }
                return httpx.Response(202, json={'id': 'up-job', 'status': 'queued'})
            if request.url.path == '/v1/upscales/up-job':
                return httpx.Response(200, json={
                    'id': 'up-job', 'status': 'completed', 'usage': {'cost': 0},
                })
            assert request.url.path == '/v1/upscales/up-job/content'
            assert request.headers.get('range') == 'bytes=0-4'
            return httpx.Response(
                206, content=b'video',
                headers={'content-type': 'video/mp4', 'content-range': 'bytes 0-4/5', 'accept-ranges': 'bytes'},
            )

        async with video_client(tmp_path, handler, rules=UPSCALER_RULES) as (client, services, events):
            created = await client.post('/v1/videos', json={
                'model': UPSCALER_MODEL,
                'video_url': 'https://example.com/input.mp4',
                'resolution': '4k',
            })
            assert created.status_code == 202, created.text
            task = created.json()
            assert task['status'] == 'queued'
            status = await client.get(task['polling_url'])
            assert status.status_code == 200
            assert status.json()['status'] == 'completed'
            assert status.json()['usage']['cost'] == 0
            content = await client.get(task['content_url'], headers={'Range': 'bytes=0-4'})
            assert content.status_code == 206
            assert content.content == b'video'
            assert content.headers['content-range'] == 'bytes 0-4/5'
            job = await services.video_jobs_db.get(task['id'], 'key:7')
            assert job['billing_payload']['usage']['cost'] == 0
            assert events and all(event.usage.cost == 0 for event in events)

    asyncio.run(scenario())


HAPPYWAN_ROUTES = [
    dict(provider='bettertoken', model='happywan', target_path='/videos', request_format='bettertoken_videos'),
]
HAPPYWAN_RULES = {'videos_generations': {HAPPYWAN_MODEL: {'routes': HAPPYWAN_ROUTES}}}


def _happywan_payload(**fields):
    body = VideoRequest(model=HAPPYWAN_MODEL, prompt='cat walking', **fields)
    return build_video_payload(body, 'happywan', 'bettertoken_videos')


def test_happywan_bettertoken_payload_t2v():
    payload = _happywan_payload(duration=45, resolution='1080p', aspect_ratio='16:9')
    assert payload['model'] == 'happywan'
    assert payload['operation'] == 'text_to_video'
    assert payload['audio'] == {'mode': 'on'}
    assert payload['duration'] == {'mode': 'fixed', 'seconds': 45}
    assert payload['output'] == {'format': 'mp4', 'resolution': '1080p', 'aspect_ratio': '16:9'}
    for key in ('seed', 'provider_options', 'watermark', 'media'):
        assert key not in payload


def test_happywan_adaptive_aspect_ratio_and_frame_roles():
    last_frame = {**FIRST_FRAME, 'frame_type': 'last_frame'}
    payload = _happywan_payload(duration=5, aspect_ratio='adaptive', frame_images=[FIRST_FRAME, last_frame])
    assert payload['operation'] == 'image_to_video'
    assert [item['role'] for item in payload['media']] == ['first_frame', 'last_frame']
    assert payload['output']['aspect_ratio'] == 'adaptive'


def test_happywan_reference_roles():
    image = {'type': 'image_url', 'image_url': {'url': 'https://example.com/a.jpg'}}
    audio = {'type': 'audio_url', 'audio_url': {'url': 'data:audio/mpeg;base64,AAAA'}}
    payload = _happywan_payload(duration=5, input_references=[image, image, audio])
    assert payload['operation'] == 'reference_to_video'
    assert [item['role'] for item in payload['media']] == ['reference_image', 'reference_image', 'reference_audio']
    assert payload['media'][2]['source'] == 'data:audio/mpeg;base64,AAAA'


@pytest.mark.parametrize('duration, valid', [(1, False), (3, False), (4, True), (45, True), (46, False)])
def test_happywan_duration_bounds(duration, valid):
    if valid:
        assert VideoRequest(model=HAPPYWAN_MODEL, prompt='x', duration=duration).duration == duration
    else:
        with pytest.raises(ValidationError):
            VideoRequest(model=HAPPYWAN_MODEL, prompt='x', duration=duration)


@pytest.mark.parametrize('model', ['llmgateway/wan3.0', 'llmgateway/minimax-h3'])
def test_other_models_keep_duration_limit_and_reject_adaptive(model):
    for duration in (2, 30):
        assert VideoRequest(model=model, prompt='x', duration=duration).duration == duration
    with pytest.raises(ValidationError):
        VideoRequest(model=model, prompt='x', duration=31)
    with pytest.raises(ValidationError):
        VideoRequest(model=model, prompt='x', aspect_ratio='adaptive')


@pytest.mark.parametrize('fields', [
    {'seed': 1},
    {'provider_options': {'alibaba': {'prompt_extend': False}}},
    {'generate_audio': False},
])
def test_happywan_rejects_unsupported_fields(fields):
    with pytest.raises(ValidationError):
        VideoRequest(model=HAPPYWAN_MODEL, prompt='x', **fields)
    # у других моделей те же поля по-прежнему проходят
    body = VideoRequest(model=MODEL, prompt='x', **fields)
    payload = build_video_payload(body, 'wan3.0-video', 'bettertoken_videos')
    assert payload['model'] == 'wan3.0-video'


def test_happywan_route_end_to_end(tmp_path):
    models = {}
    _add_gateway_operation_models(models, HAPPYWAN_RULES)
    assert models[HAPPYWAN_MODEL]['type'] == 'video'

    async def scenario():
        def handler(request):
            assert request.url.host == 'bettertoken.example'
            if request.method == 'POST':
                assert request.url.path == '/v1/videos'
                assert request.headers['Idempotency-Key']
                payload = json.loads(request.content)
                assert payload['model'] == 'happywan'
                assert payload['audio'] == {'mode': 'on'}
                return httpx.Response(202, json={'id': 'hw-job', 'status': 'pending'})
            if request.url.path == '/v1/videos/hw-job':
                return httpx.Response(200, json={'id': 'hw-job', 'status': 'completed'})
            assert request.url.path == '/v1/videos/hw-job/content'
            return httpx.Response(200, content=b'video-bytes', headers={'content-type': 'video/mp4'})

        async with video_client(tmp_path, handler, rules=HAPPYWAN_RULES) as (client, _, _):
            created = await client.post('/v1/videos', json=dict(model=HAPPYWAN_MODEL, prompt='cat', duration=10))
            assert created.status_code == 202, created.text
            task = created.json()
            assert task['model'] == HAPPYWAN_MODEL
            status = await client.get(task['polling_url'])
            assert status.json()['status'] == 'completed'
            content = await client.get(task['content_url'])
            assert content.content == b'video-bytes'

    asyncio.run(scenario())


def test_happywan_provider_422_is_passed_through_without_fallback(tmp_path):
    async def scenario():
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(422, json={'error': {'code': 'media_role', 'message': 'mixed media roles'}})

        image = {'type': 'image_url', 'image_url': {'url': 'https://example.com/a.jpg'}}
        body = dict(
            model=HAPPYWAN_MODEL, prompt='cat', duration=5,
            frame_images=[FIRST_FRAME], input_references=[image],
        )
        async with video_client(tmp_path, handler, rules=HAPPYWAN_RULES) as (client, services, _events):
            response = await client.post('/v1/videos', json=body)
            assert response.status_code == 422
            assert len(calls) == 1
            insert = services.fallback_events_db.insert_event
            assert insert.call_count == 1
            assert 'code=media_role' in insert.call_args.kwargs['error_message']

    asyncio.run(scenario())


def test_download_accounts_once_with_range_and_concurrent_poll(tmp_path):
    async def scenario():
        calls = []

        def handler(request):
            calls.append(request)
            if request.method == 'POST':
                return httpx.Response(202, json={'id': 'bt-download', 'status': 'queued'})
            if request.url.path.endswith('/content'):
                return httpx.Response(206, content=b'video', headers={'content-range': 'bytes 0-4/5'})
            return httpx.Response(200, json={
                'id': 'bt-download', 'status': 'completed',
                'billing': {'currency': 'USD', 'status': 'held', 'reserved_amount': '0.47', 'net_amount': '0'},
            })

        async with video_client(tmp_path, handler) as (client, services, events):
            task = (await client.post('/v1/videos', json=BODY)).json()
            download, poll = await asyncio.gather(
                client.get(task['content_url'], headers={'Range': 'bytes=0-4'}),
                client.get(task['polling_url']),
            )
            assert download.status_code == 206 and download.content == b'video'
            assert poll.json()['billing']['status'] == 'held'
            assert poll.json()['billing']['net_amount'] == '0'
            assert all(event.usage.is_estimated for event in events)
            assert len({event.billing_fingerprint for event in events}) == 1
            assert all(event.usage.cost == 0.47 for event in events)
            assert any(call.headers.get('range') == 'bytes=0-4' for call in calls)
            status_calls = sum(call.method == 'GET' and not call.url.path.endswith('/content') for call in calls)
            again = await client.get(task['content_url'])
            assert again.content == b'video'
            assert sum(call.method == 'GET' and not call.url.path.endswith('/content') for call in calls) == status_calls
            job = await services.video_jobs_db.get(task['id'], 'key:7')
            assert job['billing_payload']['usage']['is_estimated'] is True
    asyncio.run(scenario())


def test_ruble_held_estimate_stays_frozen_after_settlement(tmp_path):
    async def scenario():
        settled = False

        def handler(request):
            nonlocal settled
            if request.url.host == 'bettertoken.example':
                return httpx.Response(422, json={'error': 'refused'})
            if request.method == 'POST':
                return httpx.Response(202, json={'id': 'rub-job', 'status': 'queued'})
            billing = {'currency': 'RUB', 'status': 'settled', 'net_amount': '20', 'private': 'secret'} if settled else {
                'currency': 'RUB', 'status': 'held', 'reserved_amount': '24', 'net_amount': '0', 'private': 'secret',
            }
            settled = True
            return httpx.Response(200, json={'id': 'rub-job', 'status': 'completed', 'billing': billing})

        async with video_client(tmp_path, handler) as (client, _, events):
            task = (await client.post('/v1/videos', json=BODY)).json()
            first = (await client.get(task['polling_url'])).json()
            second = (await client.get(task['polling_url'])).json()
            assert first['usage'] == second['usage'] == {'cost': 0.3, 'is_estimated': True}
            assert first['billing'] == {'currency': 'RUB', 'status': 'held', 'reserved_amount': '24', 'net_amount': '0'}
            assert second['billing'] == {'currency': 'RUB', 'status': 'settled', 'net_amount': 20.0}
            assert all(event.usage.is_estimated and event.usage.cost == 0.3 for event in events)
            assert events[0].billing_fingerprint == events[1].billing_fingerprint
    asyncio.run(scenario())


def test_download_without_prior_poll_accounts_and_repeats_without_status(tmp_path):
    async def scenario():
        status_calls = 0

        def handler(request):
            nonlocal status_calls
            if request.method == 'POST':
                return httpx.Response(202, json={'id': 'download-only', 'status': 'queued'})
            if request.url.path.endswith('/content'):
                return httpx.Response(200, content=b'video')
            status_calls += 1
            assert status_calls == 1
            return httpx.Response(200, json={
                'id': 'download-only', 'status': 'completed', 'usage': {'cost': 0.4},
            })

        async with video_client(tmp_path, handler) as (client, _, events):
            task = (await client.post('/v1/videos', json=BODY)).json()
            for _ in range(2):
                response = await client.get(task['content_url'])
                assert response.content == b'video'
                assert response.headers['x-cost-usd'] == '0.4'
            assert status_calls == 1
            assert len(events) == 2
            assert events[0].billing_fingerprint == events[1].billing_fingerprint
    asyncio.run(scenario())


@pytest.mark.parametrize('status_code', [200, 503])
def test_download_requires_completed_status_before_fetching_content(tmp_path, status_code):
    async def scenario():
        def handler(request):
            assert not request.url.path.endswith('/content')
            code = 202 if request.method == 'POST' else status_code
            return httpx.Response(code, json={'id': 'not-ready', 'status': 'queued'})

        async with video_client(tmp_path, handler) as (client, services, events):
            task = (await client.post('/v1/videos', json=BODY)).json()
            response = await client.get(task['content_url'])
            assert response.status_code == (409 if status_code == 200 else 503)
            assert not events
            assert services.accounting_service.release.await_count == 2

    asyncio.run(scenario())


def test_video_recover_accepted_request_after_restart(tmp_path):
    async def scenario():
        alias = 'request_' + uuid4().hex
        calls = []

        def handler(request):
            calls.append(request.method)
            if request.method == 'POST':
                assert request.headers['Idempotency-Key'] == alias
                return httpx.Response(202, json={'id': 'bt-9', 'status': 'queued'})
            assert request.url.path.endswith('/videos/bt-9')
            return httpx.Response(200, json={'id': 'bt-9', 'status': 'in_progress'})

        async with video_client(tmp_path, handler) as (client, _, _):
            task = (await client.post('/v1/videos', json=BODY, headers={'Idempotency-Key': alias})).json()
        async with video_client(tmp_path, handler, key_id=8) as (client, _, _):
            assert (await client.get('/v1/videos/' + alias)).status_code == 404
        async with video_client(tmp_path, handler) as (client, _, _):
            recovered = await client.get('/v1/videos/' + alias)
            assert recovered.status_code == 200
            assert recovered.json()['id'] == task['id']
            assert calls == ['POST', 'GET']
    asyncio.run(scenario())
