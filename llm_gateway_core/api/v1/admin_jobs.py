"""Master-only page and API for background jobs: video, PDF and deep research.

For video and PDF jobs the gateway keeps the provider's answer from the latest client poll
(``db/job_status.py``): ``status`` is ``running``, ``completed`` or ``failed`` with
``status_error`` and ``status_updated_at``, or ``unknown`` if the job was never observed with a
status. The gateway does not poll providers itself, so the state freezes when the client stops
asking. A video job with a frozen charge is always ``completed``. The status filter is applied
in SQL, before the limit. Deep research keeps no history: only the live runner state (active
runs and capacity) is reported.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from llm_gateway_core.api.v1.stats import _capture_app_services, _is_master_caller
from llm_gateway_core.config.paths import STATIC_DIR
from llm_gateway_core.utils.html_cache import get_template

logger = logging.getLogger(__name__)

admin_jobs_router = APIRouter()

DEFAULT_JOBS_LIMIT = 200
MAX_JOBS_LIMIT = 500


def _require_master(request: Request) -> None:
    if not _is_master_caller(request):
        raise HTTPException(status_code=403, detail="This endpoint is reserved for the master API key")


def _owner_name(owner: str, key_names: dict[int, str]) -> str | None:
    if owner == "master":
        return "master"
    prefix, _, raw_id = owner.partition(":")
    if prefix == "key" and raw_id.isdigit():
        return key_names.get(int(raw_id))
    return None


@admin_jobs_router.get("/ui/jobs", response_class=HTMLResponse, tags=["Jobs UI"])
async def get_jobs_page(request: Request) -> HTMLResponse:
    html_path = STATIC_DIR / "jobs.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Jobs page not found.")
    try:
        return HTMLResponse(content=await get_template(html_path))
    except Exception as exc:
        logger.exception("Error reading jobs HTML")
        raise HTTPException(status_code=500, detail="Could not load jobs page.") from exc


@admin_jobs_router.get("/admin/jobs", response_class=JSONResponse)
async def get_jobs(
    request: Request,
    type: Literal["video", "pdf"] | None = Query(default=None),
    status: Literal["running", "completed", "failed", "unknown"] | None = Query(default=None),
    limit: int = Query(default=DEFAULT_JOBS_LIMIT, ge=1, le=MAX_JOBS_LIMIT),
) -> JSONResponse:
    _require_master(request)
    services = _capture_app_services(request)
    key_names = {key.id: key.name for key in await asyncio.to_thread(services.api_keys_db.list_all)}

    jobs: list[dict[str, Any]] = []
    truncated = False
    if type in (None, "video"):
        # limit + 1: лишняя строка отличает «ровно limit» от «есть ещё».
        rows = await services.video_jobs_db.list_recent(limit + 1, status=status)
        truncated = truncated or len(rows) > limit
        rows = rows[:limit]
        for row in rows:
            jobs.append(
                {
                    "id": row["id"],
                    "type": "video",
                    "provider": row["provider"],
                    "gateway_model": row["gateway_model"],
                    "owner": row["owner"],
                    "owner_name": _owner_name(row["owner"], key_names),
                    "status": row["status"],
                    "status_error": row["status_error"],
                    "status_updated_at": row["status_updated_at"],
                    "created_at": row["created_at"],
                }
            )
    if type in (None, "pdf"):
        rows = await services.pdf_jobs_db.list_recent(limit + 1, status=status)
        truncated = truncated or len(rows) > limit
        rows = rows[:limit]
        for row in rows:
            jobs.append(
                {
                    "id": row["job_id"],
                    "type": "pdf",
                    "provider": row["provider"],
                    "gateway_model": row["gateway_model"],
                    "owner": row["owner"],
                    "owner_name": _owner_name(row["owner"], key_names),
                    "status": row["status"],
                    "status_error": row["status_error"],
                    "status_updated_at": row["status_updated_at"],
                    "created_at": row["created_at"],
                }
            )
    jobs.sort(key=lambda job: job["created_at"], reverse=True)

    runner = services.deep_research_process_runner
    return JSONResponse(
        content={
            "jobs": jobs[:limit],
            "limit": limit,
            "truncated": truncated or len(jobs) > limit,
            "deep_research": {
                "state": runner.state.value,
                "active": runner.active_process_count,
                "capacity": runner.capacity,
            },
        }
    )
