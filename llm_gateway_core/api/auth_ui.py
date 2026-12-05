import asyncio
import html
import logging
from typing import TYPE_CHECKING, cast

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from ..config.paths import STATIC_DIR
from ..config.settings import settings
from .error_envelope import error_response
from ..utils.html_cache import get_template
from ..middleware.auth import (
    ACCESS_DENIED_PATH,
    API_KEY_DISABLED_DETAIL,
    DEFAULT_UI_PATH,
    ROLE_MASTER,
    ROLE_USER,
    SESSION_HMAC_CONFIGURATION_ERROR,
    _note_auth_failure,
    _note_auth_success,
    _tokens_match,
    build_login_redirect_path,
    clear_authenticated_session_cookie,
    create_authenticated_session,
    is_session_hmac_configured,
    is_request_authenticated,
    normalize_next_path,
    set_authenticated_session_cookie,
)
from ..services.rejection_audit import record_request_rejection
from ..utils.client_ip import get_client_ip
from ..services.ip_blocklist import PERMANENT_BLOCK

if TYPE_CHECKING:
    from ..services.ip_blocklist import IpBlockGuard
    from ..services.runtime_config import AppServices

auth_router = APIRouter()

LOGIN_TEMPLATE_PATH = STATIC_DIR / "login.html"
ACCESS_DENIED_TEMPLATE_PATH = STATIC_DIR / "access-denied.html"


def _invalid_login_response(
    request: Request,
    guard: "IpBlockGuard | None",
) -> JSONResponse:
    record_request_rejection(
        request,
        status_code=status.HTTP_401_UNAUTHORIZED,
        reason="Invalid API Key",
        category="auth_invalid",
    )
    _note_auth_failure(request, guard)
    response = error_response(
        request,
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API Key",
        code="auth_invalid_api_key",
    )
    clear_authenticated_session_cookie(response)
    return response


def _disabled_login_response(
    request: Request,
    guard: "IpBlockGuard | None",
) -> JSONResponse:
    record_request_rejection(
        request,
        status_code=status.HTTP_401_UNAUTHORIZED,
        reason=API_KEY_DISABLED_DETAIL,
        category="key_disabled",
    )
    _note_auth_failure(request, guard)
    response = error_response(
        request,
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API Key",
        code="auth_invalid_api_key",
    )
    clear_authenticated_session_cookie(response)
    return response


async def _render_login_page(next_path: str, error_message: str | None = None) -> HTMLResponse:
    if not LOGIN_TEMPLATE_PATH.exists():
        logging.error(f"Login HTML file not found at {LOGIN_TEMPLATE_PATH}")
        raise HTTPException(status_code=404, detail="Login page not found.")

    try:
        template = await get_template(LOGIN_TEMPLATE_PATH)
    except HTTPException:
        raise
    except Exception as exc:
        logging.error(f"Error reading login HTML file: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not load login page.") from exc

    safe_next = html.escape(next_path, quote=True)
    safe_error = html.escape(error_message or "", quote=False)
    html_content = (
        template.replace("__NEXT__", safe_next)
        .replace("__ERROR_DISPLAY__", "block" if error_message else "none")
        .replace("__ERROR_MESSAGE__", safe_error)
    )
    return HTMLResponse(content=html_content)


@auth_router.get("/", include_in_schema=False)
async def root_redirect(request: Request):
    if is_request_authenticated(request):
        return RedirectResponse(url=DEFAULT_UI_PATH, status_code=status.HTTP_303_SEE_OTHER)

    return RedirectResponse(
        url=build_login_redirect_path(request, DEFAULT_UI_PATH),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@auth_router.get("/auth/login", response_class=HTMLResponse, include_in_schema=False)
async def login_page(request: Request, next: str | None = None):
    next_path = normalize_next_path(next)
    if is_request_authenticated(request):
        return RedirectResponse(url=next_path, status_code=status.HTTP_303_SEE_OTHER)

    return await _render_login_page(next_path)


@auth_router.get(ACCESS_DENIED_PATH, response_class=HTMLResponse, include_in_schema=False)
async def access_denied_page(request: Request):
    """Serves the page explaining why a master-only UI section was denied."""
    if not ACCESS_DENIED_TEMPLATE_PATH.exists():
        logging.error(f"Access denied HTML file not found at {ACCESS_DENIED_TEMPLATE_PATH}")
        raise HTTPException(status_code=404, detail="Access denied page not found.")
    try:
        return HTMLResponse(content=await get_template(ACCESS_DENIED_TEMPLATE_PATH))
    except HTTPException:
        raise
    except Exception as exc:
        logging.error(f"Error reading access denied HTML file: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not load access denied page.") from exc


@auth_router.post("/auth/login", include_in_schema=False)
async def login_submit(request: Request):
    next_path = DEFAULT_UI_PATH
    services = cast("AppServices", request.app.state.services)
    api_keys_db = services.api_keys_db
    guard = services.ip_block_guard
    if guard is not None:
        client_ip = get_client_ip(request)
        if client_ip:
            retry_after = guard.check_blocked(client_ip)
            if retry_after == PERMANENT_BLOCK:
                return error_response(
                    request,
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="IP address is permanently blocked. Contact the administrator.",
                    code="ip_permanently_blocked",
                )
            if retry_after is not None:
                return error_response(
                    request,
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed authentication attempts. Try again later.",
                    code="auth_rate_limited",
                    headers={"Retry-After": str(retry_after)},
                )

    try:
        payload = await request.json()
    except Exception:
        return error_response(
            request,
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be a JSON object",
            code="auth_invalid_request",
        )

    if not isinstance(payload, dict):
        return error_response(
            request,
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be a JSON object",
            code="auth_invalid_request",
        )

    api_key = payload.get("api_key", "")
    next_path = normalize_next_path(payload.get("next"))

    if not is_session_hmac_configured():
        return error_response(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=SESSION_HMAC_CONFIGURATION_ERROR,
            code="auth_unavailable",
        )

    if not isinstance(api_key, str) or not api_key:
        return _invalid_login_response(request, guard)

    role = ROLE_MASTER
    key_id: int | None = None
    if _tokens_match(api_key, settings.gateway_api_key):
        role = ROLE_MASTER
    else:
        record = await asyncio.to_thread(api_keys_db.get_by_key, api_key)
        if record is None:
            return _invalid_login_response(request, guard)
        if record.disabled:
            return _disabled_login_response(request, guard)
        role = ROLE_USER
        key_id = record.id

    session_id = create_authenticated_session(
        role=role,
        key_id=key_id,
        generation=services.ui_session_revocations.generation,
    )
    response = JSONResponse(content={"redirect_to": next_path, "role": role})
    set_authenticated_session_cookie(response, session_id)
    _note_auth_success(request, guard)
    return response


@auth_router.post("/auth/logout", include_in_schema=False)
async def logout(request: Request):
    # Revoke the presented session server-side so copies of the cookie stop
    # working too. A failed write propagates (500) and keeps the cookie, so
    # the user sees that logout did not happen. Bearer callers have no claims.
    claims = getattr(request.state, "llmgateway_session_claims", None)
    if claims is not None:
        services = cast("AppServices", request.app.state.services)
        await asyncio.to_thread(services.ui_session_revocations.revoke, claims.nonce)
    response = JSONResponse(content={"redirect_to": build_login_redirect_path(request, DEFAULT_UI_PATH)})
    clear_authenticated_session_cookie(response)
    return response


@auth_router.post("/auth/logout-all", include_in_schema=False)
async def logout_all(request: Request):
    # Master-only and CSRF-checked by ApiKeyAuthMiddleware. Bumping the
    # generation ends every browser session, the current one included.
    services = cast("AppServices", request.app.state.services)
    await asyncio.to_thread(services.ui_session_revocations.bump_generation)
    response = JSONResponse(content={"redirect_to": build_login_redirect_path(request, DEFAULT_UI_PATH)})
    clear_authenticated_session_cookie(response)
    return response


@auth_router.get("/auth/me", include_in_schema=False)
async def auth_me(request: Request):
    if not is_request_authenticated(request):
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": "Not authenticated"},
        )
    role = getattr(request.state, "api_key_role", None)
    key_id = getattr(request.state, "api_key_id", None)
    record = getattr(request.state, "api_key_record", None)
    payload = {
        "role": role,
        "key_id": key_id,
        "name": record.name if record is not None else None,
    }
    return JSONResponse(content=payload)
