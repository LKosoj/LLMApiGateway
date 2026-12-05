"""Governance rejection audit: collect HTTP request context and write it to RejectionsDB."""

import logging
from typing import TYPE_CHECKING, cast

from fastapi import Request

from ..utils.client_ip import get_client_ip
from ..utils.usage_tracking import extract_request_x_title

if TYPE_CHECKING:
    from .runtime_config import AppServices

logger = logging.getLogger(__name__)


def record_request_rejection(
    request: Request,
    *,
    status_code: int,
    reason: str,
    category: str,
) -> None:
    """Record a governance rejection through the typed application container.

    A missing container is an application wiring error and is allowed to
    propagate. Failures while preparing or writing the audit event are logged
    and isolated so they cannot suppress the caller's error response.
    """
    services = cast("AppServices", request.app.state.services)
    db = services.rejections_db

    try:
        request_id = getattr(request.state, "llmgateway_request_id", None) or getattr(
            request.state, "llmgateway_active_request_id", None
        )
        api_key_id = getattr(request.state, "api_key_id", None)
        auth_source = getattr(request.state, "gateway_auth_source", None)
        x_title = extract_request_x_title(request)
        client_ip = get_client_ip(request)
        db.insert_rejection(
            request_id=request_id,
            api_key_id=api_key_id,
            path=request.url.path,
            method=request.method,
            client_ip=client_ip,
            status_code=status_code,
            category=category,
            reason=reason,
            auth_source=auth_source,
            x_title=x_title,
        )
    except Exception:
        logger.exception(
            "Unexpected error in record_request_rejection (path=%s status=%s category=%s)",
            getattr(request.url, "path", "?"),
            status_code,
            category,
        )
