"""Last known state of video/PDF jobs, written while the client polls."""

import sqlite3

import httpx
import pytest

from llm_gateway_core.db.job_status import observe_job_status
from llm_gateway_core.db.pdf_jobs_db import PdfJobsDB
from llm_gateway_core.db.video_jobs_db import VideoJobsDB
from tests._async_compat import run_async
from tests.test_videos import BODY, video_client

SUCCESS = frozenset({"completed", "done"})
FAILURE = frozenset({"failed", "expired"})


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"status": "Completed"}, ("completed", None)),
        ({"status": " done "}, ("completed", None)),
        ({"status": "queued"}, ("running", None)),
        ({"status": "failed", "error": {"message": " boom "}}, ("failed", "boom")),
        ({"status": "failed", "error": "plain"}, ("failed", "plain")),
        ({"status": "expired", "message": "too old"}, ("failed", "too old")),
        ({"status": "failed", "error": {"code": 5}}, ("failed", None)),
        ({"status": "failed", "error": "x" * 900}, ("failed", "x" * 500)),
        ({"status": ""}, None),
        ({"status": 3}, None),
        ({"id": "no-status"}, None),
        (["not", "a", "mapping"], None),
    ],
)
def test_observe_job_status_maps_provider_answer(payload, expected):
    assert observe_job_status(payload, success=SUCCESS, failure=FAILURE) == expected


def test_old_job_tables_get_status_columns_and_keep_rows(tmp_path):
    video_path, pdf_path = tmp_path / "video.db", tmp_path / "pdf.db"
    with sqlite3.connect(video_path) as connection:
        connection.execute(
            "CREATE TABLE video_jobs (id TEXT PRIMARY KEY, owner TEXT NOT NULL, gateway_model TEXT NOT NULL, "
            "provider TEXT NOT NULL, route TEXT NOT NULL, upstream_id TEXT NOT NULL, created_at TEXT NOT NULL, "
            "billing_payload TEXT, UNIQUE(owner, provider, upstream_id))"
        )
        connection.execute(
            "INSERT INTO video_jobs VALUES ('video_old', 'master', 'gw/v', 'p', '{\"provider\": \"p\"}', "
            "'up-old', '2026-01-01T00:00:00+00:00', NULL)"
        )
    with sqlite3.connect(pdf_path) as connection:
        connection.execute(
            "CREATE TABLE pdf_jobs (provider TEXT NOT NULL, job_id TEXT NOT NULL, owner TEXT NOT NULL, "
            "gateway_model TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (provider, job_id))"
        )
        connection.execute("INSERT INTO pdf_jobs VALUES ('conv', 'old', 'master', 'gw/pdf', '2026-01-01T00:00:00+00:00')")

    video_db, pdf_db = VideoJobsDB(video_path), PdfJobsDB(pdf_path)
    VideoJobsDB(video_path)  # повторное открытие не падает на уже добавленных колонках

    [old_video] = run_async(video_db.list_recent(10))
    [old_pdf] = run_async(pdf_db.list_recent(10))
    assert (old_video["status"], old_video["status_error"], old_video["status_updated_at"]) == ("unknown", None, None)
    assert (old_pdf["status"], old_pdf["status_error"], old_pdf["status_updated_at"]) == ("unknown", None, None)

    new_video = run_async(video_db.create("master", "gw/v", {"provider": "p"}, "up-new"))
    run_async(video_db.record_status(new_video["id"], "failed", "boom"))
    run_async(pdf_db.create("conv", "new", "master", "gw/pdf"))
    run_async(pdf_db.record_status("conv", "new", "running", None))

    [failed] = run_async(video_db.list_recent(10, status="failed"))
    assert (failed["id"], failed["status_error"]) == (new_video["id"], "boom")
    assert failed["status_updated_at"]
    assert [row["job_id"] for row in run_async(pdf_db.list_recent(10, status="running"))] == ["new"]
    assert [row["job_id"] for row in run_async(pdf_db.list_recent(10, status="unknown"))] == ["old"]


def test_frozen_video_charge_wins_over_recorded_status(tmp_path):
    db = VideoJobsDB(tmp_path / "video.db")
    job = run_async(db.create("master", "gw/v", {"provider": "p"}, "up-1"))
    run_async(db.record_status(job["id"], "running", None))
    run_async(db.freeze_billing(job["id"], {"cost": 1.0}))

    assert [row["status"] for row in run_async(db.list_recent(10))] == ["completed"]
    assert [row["id"] for row in run_async(db.list_recent(10, status="completed"))] == [job["id"]]
    assert run_async(db.list_recent(10, status="running")) == []


def test_video_polls_record_latest_provider_state(tmp_path):
    answers = iter([
        {"id": "upstream-1", "status": "queued"},
        {"id": "upstream-1", "status": "in_progress"},
        {"id": "upstream-1", "status": "failed", "error": {"message": "generation failed"}},
    ])

    def handler(request):
        return httpx.Response(200, json=next(answers))

    async def scenario():
        async with video_client(tmp_path, handler) as (client, services, _events):
            store = services.video_jobs_db
            created = (await client.post("/v1/videos", json=BODY)).json()
            states = [(await store.list_recent(1))[0]]
            await client.get(created["polling_url"])
            states.append((await store.list_recent(1))[0])
            failed = await client.get(created["polling_url"])
            states.append((await store.list_recent(1))[0])
        return failed, states

    failed, states = run_async(scenario())
    assert failed.json()["status"] == "failed"
    assert [(row["status"], row["status_error"]) for row in states] == [
        ("running", None), ("running", None), ("failed", "generation failed"),
    ]
    assert all(row["status_updated_at"] for row in states)


def test_video_poll_error_keeps_last_known_state(tmp_path):
    answers = iter([
        httpx.Response(200, json={"id": "upstream-1", "status": "queued"}),
        httpx.Response(503, json={"error": "busy"}),
    ])

    async def scenario():
        async with video_client(tmp_path, lambda _request: next(answers)) as (client, services, _events):
            created = (await client.post("/v1/videos", json=BODY)).json()
            poll = await client.get(created["polling_url"])
            return poll, (await services.video_jobs_db.list_recent(1))[0]

    poll, row = run_async(scenario())
    assert poll.status_code == 503
    assert (row["status"], row["status_error"]) == ("running", None)
