from datetime import datetime

from llm_gateway_core.db.pdf_jobs_db import PdfJobsDB
from tests._async_compat import run_async


def test_create_then_get_returns_stored_row(tmp_path) -> None:
    db = PdfJobsDB(db_path=tmp_path / "pdf_jobs.db")

    created = run_async(db.create("converter", "job-1", "key:7", "gateway/pdf"))
    stored = run_async(db.get("converter", "job-1", "key:7"))

    assert stored == created
    assert {key: stored[key] for key in ("provider", "job_id", "owner", "gateway_model")} == {
        "provider": "converter",
        "job_id": "job-1",
        "owner": "key:7",
        "gateway_model": "gateway/pdf",
    }
    assert datetime.fromisoformat(stored["created_at"]).tzinfo is not None


def test_get_hides_job_from_other_owner(tmp_path) -> None:
    db = PdfJobsDB(db_path=tmp_path / "pdf_jobs.db")
    run_async(db.create("converter", "job-1", "key:7", "gateway/pdf"))

    assert run_async(db.get("converter", "job-1", "key:8")) is None
    assert run_async(db.get("converter", "job-1", "master")) is None


def test_get_is_scoped_by_provider(tmp_path) -> None:
    db = PdfJobsDB(db_path=tmp_path / "pdf_jobs.db")
    run_async(db.create("converter", "job-1", "key:7", "gateway/pdf"))

    assert run_async(db.get("converter-b", "job-1", "key:7")) is None


def test_create_is_idempotent_and_keeps_first_owner(tmp_path) -> None:
    db = PdfJobsDB(db_path=tmp_path / "pdf_jobs.db")
    first = run_async(db.create("converter", "job-1", "key:7", "gateway/pdf"))

    repeated = run_async(db.create("converter", "job-1", "key:7", "gateway/pdf-b"))
    foreign = run_async(db.create("converter", "job-1", "key:8", "gateway/pdf"))

    assert repeated == first
    assert foreign == first
    assert run_async(db.get("converter", "job-1", "key:8")) is None


def test_rows_survive_new_instance(tmp_path) -> None:
    db_path = tmp_path / "pdf_jobs.db"
    created = run_async(PdfJobsDB(db_path=db_path).create("converter", "job-1", "master", "gateway/pdf"))

    assert run_async(PdfJobsDB(db_path=db_path).get("converter", "job-1", "master")) == created
