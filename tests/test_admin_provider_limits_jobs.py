"""Master-only endpoints of the UI-D pages: provider limits and background jobs."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_gateway_core.api.v1.admin_jobs import admin_jobs_router
from llm_gateway_core.api.v1.admin_provider_limits import admin_provider_limits_router
from llm_gateway_core.config.loader import ConfigLoader
from llm_gateway_core.config.schemas import UpstreamQuotaConfig
from llm_gateway_core.db.api_keys_db import ApiKeyRecord
from llm_gateway_core.db.pdf_jobs_db import PdfJobsDB
from llm_gateway_core.db.video_jobs_db import VideoJobsDB
from llm_gateway_core.middleware.auth import (
    ApiKeyAuthMiddleware,
    ROLE_USER,
    SESSION_COOKIE_NAME,
    create_authenticated_session,
)
from llm_gateway_core.middleware.runtime_snapshot import RuntimeSnapshotMiddleware
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState, fingerprint_api_key
from tests._async_compat import run_async
from tests.runtime_test_support import installed_runtime

MASTER_KEY = "test-ui-d-master"
SECRET_UPSTREAM_KEY = "sk-super-secret-upstream-key"
USER_RECORD = ApiKeyRecord(
    id=11, name="alice", api_key="virtual-key", budget_usd=None, spent_usd=0.0, rpm=None, tpm=None, disabled=False
)


class _FakeApiKeysDB:
    def get_by_id(self, key_id: int) -> ApiKeyRecord | None:
        return USER_RECORD if key_id == USER_RECORD.id else None

    def list_all(self) -> list[ApiKeyRecord]:
        return [USER_RECORD]


def _loader(providers: dict) -> ConfigLoader:
    loader = ConfigLoader()
    loader.providers_config = providers
    loader.fallback_rules = {}
    loader.operation_rules = {}
    loader.fusion_rules = {}
    loader.model_rules = {}
    return loader


def _build_app(providers: dict, state: UpstreamRoutingState, tmp_path: Path) -> FastAPI:
    video_db = VideoJobsDB(tmp_path / "video.db")
    pdf_db = PdfJobsDB(tmp_path / "pdf.db")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with installed_runtime(
            app,
            config_loader=_loader(providers),
            upstream_routing_state=state,
            video_jobs_db=video_db,
            pdf_jobs_db=pdf_db,
            api_keys_db=_FakeApiKeysDB(),
        ):
            yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(admin_provider_limits_router, prefix="/v1")
    app.include_router(admin_jobs_router, prefix="/v1")
    app.add_middleware(RuntimeSnapshotMiddleware)
    app.add_middleware(ApiKeyAuthMiddleware)
    app.state.test_video_db = video_db
    app.state.test_pdf_db = pdf_db
    return app


@pytest.fixture(autouse=True)
def _master_key():
    with patch("llm_gateway_core.middleware.auth.settings.gateway_api_key", MASTER_KEY):
        yield


MASTER = {"Authorization": f"Bearer {MASTER_KEY}"}


def _user_client(client: TestClient) -> None:
    client.cookies.set(SESSION_COOKIE_NAME, create_authenticated_session(role=ROLE_USER, key_id=USER_RECORD.id))


@pytest.mark.parametrize("path", ["/v1/admin/provider-limits", "/v1/admin/jobs"])
def test_user_gets_403_on_admin_endpoints(tmp_path, path):
    app = _build_app({}, UpstreamRoutingState(), tmp_path)
    with TestClient(app) as client:
        _user_client(client)
        assert client.get(path, headers={"Accept": "application/json"}).status_code == 403


def test_provider_limits_empty_state(tmp_path):
    providers = {"plain": SimpleNamespace(upstream_limits=None, models=None)}
    app = _build_app(providers, UpstreamRoutingState(), tmp_path)
    with TestClient(app) as client:
        response = client.get("/v1/admin/provider-limits", headers=MASTER)
    assert response.status_code == 200
    assert response.json() == {"providers": []}


def test_provider_limits_show_config_usage_and_observed_without_secrets(tmp_path):
    fingerprint = fingerprint_api_key(SECRET_UPSTREAM_KEY)
    state = UpstreamRoutingState()
    state.record_attempt_start("limited", "model-a", fingerprint)
    state.record_tokens("limited", "model-a", fingerprint, 120)
    state.record_observed_limit(
        "limited", "model-a", fingerprint, "rpm",
        limit=60, remaining=59, reset_at_monotonic=None, source="header",
    )
    providers = {
        "limited": SimpleNamespace(
            upstream_limits=UpstreamQuotaConfig(rpm=30, max_concurrency=2),
            models={"model-a": {"upstream_limits": {"tpd": 1000}}, "model-b": {"input_rate": 1}},
            apikey=SECRET_UPSTREAM_KEY,
        ),
        "plain": SimpleNamespace(upstream_limits=None, models=None, apikey="sk-other"),
    }
    app = _build_app(providers, state, tmp_path)
    with TestClient(app) as client:
        response = client.get("/v1/admin/provider-limits", headers=MASTER)
    assert response.status_code == 200
    body = response.json()
    assert [item["provider"] for item in body["providers"]] == ["limited"]
    provider = body["providers"][0]
    assert provider["limits"] == {"rpm": 30, "max_concurrency": 2}
    assert provider["models"] == [{"model": "model-a", "limits": {"tpd": 1000}}]
    [key] = provider["keys"]
    assert key["upstream_key_fingerprint"] == fingerprint
    assert key["usage"]["requests_last_minute"] == 1
    assert key["usage"]["tokens_last_minute"] == 120
    assert key["observed"]["rpm"]["limit"] == 60
    assert key["observed"]["rpm"]["remaining"] == 59
    assert SECRET_UPSTREAM_KEY not in response.text
    assert "sk-other" not in response.text
    # чтение окон не потребляет их: повторный запрос даёт те же числа
    with TestClient(app) as client:
        again = client.get("/v1/admin/provider-limits", headers=MASTER).json()
    assert again["providers"][0]["keys"][0]["usage"] == key["usage"]


def test_provider_limits_include_provider_with_only_observed_limits(tmp_path):
    state = UpstreamRoutingState()
    state.record_observed_limit(
        "reporter", "m", "fp1", "tpm", limit=1000, remaining=10, reset_at_monotonic=None, source="header",
    )
    providers = {"reporter": SimpleNamespace(upstream_limits=None, models=None)}
    app = _build_app(providers, state, tmp_path)
    with TestClient(app) as client:
        body = client.get("/v1/admin/provider-limits", headers=MASTER).json()
    assert body["providers"][0]["provider"] == "reporter"
    assert body["providers"][0]["limits"] == {}
    assert body["providers"][0]["keys"][0]["observed"]["tpm"]["remaining"] == 10


def test_jobs_empty_state_reports_deep_research_runner(tmp_path):
    app = _build_app({}, UpstreamRoutingState(), tmp_path)
    with TestClient(app) as client:
        response = client.get("/v1/admin/jobs", headers=MASTER)
    assert response.status_code == 200
    body = response.json()
    assert body["jobs"] == []
    assert body["truncated"] is False
    assert body["deep_research"]["active"] == 0
    assert body["deep_research"]["capacity"] >= 1
    assert isinstance(body["deep_research"]["state"], str)


def test_jobs_list_filters_and_owner_names_without_route_or_billing_payload(tmp_path):
    app = _build_app({}, UpstreamRoutingState(), tmp_path)
    video_db: VideoJobsDB = app.state.test_video_db
    pdf_db: PdfJobsDB = app.state.test_pdf_db
    route = {"provider": "vprov", "api_key": SECRET_UPSTREAM_KEY}
    pending = run_async(video_db.create("key:11", "gw/video", route, "up-1"))
    done = run_async(video_db.create("master", "gw/video", route, "up-2"))
    run_async(video_db.freeze_billing(done["id"], {"cost": 1.0, "note": "billing-secret"}))
    run_async(pdf_db.create("pprov", "pdf-job-1", "key:99", "gw/pdf"))

    with TestClient(app) as client:
        everything = client.get("/v1/admin/jobs", headers=MASTER).json()
        only_pdf = client.get("/v1/admin/jobs", params={"type": "pdf"}, headers=MASTER).json()
        only_done = client.get("/v1/admin/jobs", params={"status": "completed"}, headers=MASTER).json()
        limited = client.get("/v1/admin/jobs", params={"limit": 1}, headers=MASTER).json()
        only_unknown = client.get("/v1/admin/jobs", params={"status": "unknown"}, headers=MASTER).json()
        raw = client.get("/v1/admin/jobs", headers=MASTER).text
        bad = client.get("/v1/admin/jobs", params={"type": "audio"}, headers=MASTER)
        bad_status = client.get("/v1/admin/jobs", params={"status": "pending"}, headers=MASTER)

    by_id = {job["id"]: job for job in everything["jobs"]}
    assert set(by_id) == {pending["id"], done["id"], "pdf-job-1"}
    assert by_id[pending["id"]]["status"] == "unknown"
    assert by_id[pending["id"]]["owner_name"] == "alice"
    assert by_id[done["id"]]["status"] == "completed"
    assert by_id[done["id"]]["owner_name"] == "master"
    assert by_id["pdf-job-1"]["status"] == "unknown"
    assert by_id["pdf-job-1"]["owner_name"] is None
    assert [job["id"] for job in only_pdf["jobs"]] == ["pdf-job-1"]
    assert [job["id"] for job in only_done["jobs"]] == [done["id"]]
    assert len(limited["jobs"]) == 1 and limited["truncated"] is True
    assert {job["id"] for job in only_unknown["jobs"]} == {pending["id"], "pdf-job-1"}
    assert SECRET_UPSTREAM_KEY not in raw and "billing-secret" not in raw
    assert json.loads(raw)["jobs"][0]["gateway_model"]
    assert bad.status_code == 422
    assert bad_status.status_code == 422


def test_jobs_status_filter_applies_before_limit_and_truncated_is_exact(tmp_path):
    app = _build_app({}, UpstreamRoutingState(), tmp_path)
    video_db: VideoJobsDB = app.state.test_video_db
    route = {"provider": "vprov", "api_key": SECRET_UPSTREAM_KEY}
    old = run_async(video_db.create("master", "gw/video", route, "up-old"))
    run_async(video_db.freeze_billing(old["id"], {"cost": 1.0}))
    fresh = [run_async(video_db.create("master", "gw/video", route, f"up-{i}"))["id"] for i in range(3)]
    with TestClient(app) as client:
        done = client.get("/v1/admin/jobs", params={"status": "completed", "limit": 2}, headers=MASTER).json()
        unknown = client.get("/v1/admin/jobs", params={"status": "unknown", "limit": 3}, headers=MASTER).json()
        over = client.get("/v1/admin/jobs", params={"status": "unknown", "limit": 2}, headers=MASTER).json()
    # завершённая задача старше окна из limit свежих незавершённых всё равно находится
    assert [job["id"] for job in done["jobs"]] == [old["id"]]
    assert done["truncated"] is False
    # ровно limit строк: «скрыты более старые» не показываем
    assert {job["id"] for job in unknown["jobs"]} == set(fresh)
    assert unknown["truncated"] is False
    assert len(over["jobs"]) == 2 and over["truncated"] is True


def test_jobs_report_recorded_provider_state_and_filter_by_it(tmp_path):
    app = _build_app({}, UpstreamRoutingState(), tmp_path)
    video_db: VideoJobsDB = app.state.test_video_db
    pdf_db: PdfJobsDB = app.state.test_pdf_db
    route = {"provider": "vprov"}
    running = run_async(video_db.create("master", "gw/video", route, "up-run"))
    failed = run_async(video_db.create("master", "gw/video", route, "up-fail"))
    run_async(video_db.record_status(running["id"], "running", None))
    run_async(video_db.record_status(failed["id"], "failed", "quota exceeded"))
    run_async(pdf_db.create("pprov", "pdf-done", "master", "gw/pdf"))
    run_async(pdf_db.record_status("pprov", "pdf-done", "completed", None))

    with TestClient(app) as client:
        by_id = {job["id"]: job for job in client.get("/v1/admin/jobs", headers=MASTER).json()["jobs"]}
        only_failed = client.get("/v1/admin/jobs", params={"status": "failed"}, headers=MASTER).json()
        only_running = client.get("/v1/admin/jobs", params={"status": "running"}, headers=MASTER).json()
        only_done = client.get("/v1/admin/jobs", params={"status": "completed"}, headers=MASTER).json()

    assert by_id[failed["id"]]["status"] == "failed"
    assert by_id[failed["id"]]["status_error"] == "quota exceeded"
    assert by_id[failed["id"]]["status_updated_at"]
    assert by_id[running["id"]]["status"] == "running"
    assert by_id["pdf-done"]["status"] == "completed"
    assert [job["id"] for job in only_failed["jobs"]] == [failed["id"]]
    assert [job["id"] for job in only_running["jobs"]] == [running["id"]]
    # завершённую PDF-задачу фильтр completed теперь тоже находит
    assert [job["id"] for job in only_done["jobs"]] == ["pdf-done"]


def test_jobs_page_is_served_for_master_and_redirects_user(tmp_path):
    app = _build_app({}, UpstreamRoutingState(), tmp_path)
    with TestClient(app) as client:
        page = client.get("/v1/ui/jobs", headers={**MASTER, "Accept": "text/html"})
        assert page.status_code == 200
        assert 'data-i18n-page="jobs"' in page.text
        client.cookies.clear()
        _user_client(client)
        denied = client.get("/v1/ui/jobs", headers={"Accept": "text/html"}, follow_redirects=False)
        assert denied.status_code == 303


def test_empty_model_limit_is_ignored_like_routing() -> None:
    from llm_gateway_core.api.v1.admin_provider_limits import _limits_dict, _model_limits
    from llm_gateway_core.services.upstream_routing_state import UpstreamQuotaLimits

    raw = {"rpm": "", "rpd": "5", "tpm": None, "tpd": 7, "max_concurrency": 2}
    parsed = UpstreamQuotaLimits.from_mapping(raw)
    assert parsed is not None
    assert _limits_dict(raw) == {"rpd": 5, "tpd": 7, "max_concurrency": 2}
    assert _limits_dict(raw) == _limits_dict(parsed.__dict__)
    assert _model_limits(SimpleNamespace(models={"m": {"upstream_limits": raw}})) == {
        "m": {"rpd": 5, "tpd": 7, "max_concurrency": 2}
    }
