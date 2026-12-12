import asyncio
import logging
import secrets
import time
import hmac
import hashlib
import html
from typing import TYPE_CHECKING, NamedTuple, cast
from urllib.parse import quote, urlparse

from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.security import APIKeyHeader
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..api.accounting_http import (
    AccountingHttpUse,
    accounting_error_response,
    map_accounting_error,
)
from ..api.error_envelope import error_response
from ..config.settings import settings
from ..db.api_keys_db import ApiKeyRecord, ApiKeysDB
from ..services.rejection_audit import record_request_rejection
from ..middleware.content_size import (
    RUNTIME_INDEPENDENT_PATHS,
    UNMATCHED_ROUTE_STATE_KEY,
)
from ..middleware.request_logging import is_valid_request_id
from ..middleware.response_observation import response_observation_published
from ..middleware.accounting_admission import (
    AccountingRequestContext,
    get_accounting_request_context,
    publish_accounting_request_context,
    resolve_effective_http_route,
    take_accounting_request_context,
)
from ..services import session_secret
from ..services.accounting import (
    AccountingError,
    AccountingErrorCode,
    AccountingReservation,
    AccountingValidationError,
    classify_billing_policy,
)
from ..services.accounting_service import AccountingService
from ..services.active_requests import ActiveRequestsRegistry
from ..services.deep_research_accounting import (
    DEEP_RESEARCH_CONTEXT_TOKEN_PREFIX,
    DeepResearchContextError,
)
from ..services.ip_blocklist import PERMANENT_BLOCK, IpBlockGuard
from ..services.ui_session_revocations import SESSION_TTL_SECONDS
from ..utils.client_ip import get_client_ip
from ..utils.usage_tracking import extract_request_x_title

if TYPE_CHECKING:
    from ..services.runtime_config import AppServices

api_key_header = APIKeyHeader(name="Authorization", auto_error=False)
ANTHROPIC_API_KEY_HEADER_NAME = "x-api-key"

DEFAULT_UI_PATH = "/v1/ui/overview"
LOGIN_PATH = "/auth/login"
ACCESS_DENIED_PATH = "/v1/ui/access-denied"
MASTER_ONLY_REDIRECT_PATH = f"{ACCESS_DENIED_PATH}?reason=master-only"
SESSION_COOKIE_NAME = "llmgateway_session"
# Sliding expiry: a session with less than half of its TTL left is re-issued
# (same nonce and generation) on its next successful request.
SESSION_RENEW_THRESHOLD_SECONDS = SESSION_TTL_SECONDS // 2
SESSION_HMAC_CONFIGURATION_ERROR = "GATEWAY_API_KEY must be configured for session HMAC signing."
API_KEY_DISABLED_DETAIL = "api_key_disabled"
API_KEY_DISABLED_HTML = "API key disabled"
API_KEY_INVALID_DETAIL = "Invalid API Key"

ROLE_MASTER = "master"
ROLE_USER = "user"

_DEEP_RESEARCH_CHILD_ROUTES = frozenset(
    {
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/embeddings"),
        ("POST", "/v1/images/generations"),
    }
)

# Routes that have no billing policy but were rate-limited pre-refactor and
# must keep going through _admit_rate_limit_only. This is deliberately an
# allowlist, not "any policy-less route": dashboard routes such as
# GET /v1/api/quota/keys or GET /v1/ui/usage-stats also have no billing
# policy, are polled every few seconds by the UI, and share the same
# RateLimiter partitioning (by key_id only, not by route) as billed routes --
# forcing them through the rate limiter would let an open dashboard tab
# exhaust the caller's real LLM request budget.
_RATE_LIMIT_ONLY_ROUTES = frozenset(
    {
        ("GET", "/v1/audio/voices"),
        ("POST", "/v1/messages/count_tokens"),
        # anthropic_router is mounted twice (api/v1/__init__.py): once bare
        # and once under prefix="/v1" for SDKs that already add their own
        # /v1. Both registered route templates must be allowlisted, or the
        # double-prefix path bypasses RPM/TPM entirely.
        ("POST", "/v1/v1/messages/count_tokens"),
    }
)

PUBLIC_EXACT_PATHS = {*RUNTIME_INDEPENDENT_PATHS, LOGIN_PATH}
PUBLIC_PREFIXES = ("/static/",)
OPTIONAL_AUTH_PATHS = {"/"}
_CSRF_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
# Paths that accept X-Api-Key header (Anthropic SDK style authentication)
ANTHROPIC_API_PREFIXES = (
    "/v1/messages",
    "/v1/models",
    "/v1/v1/messages",
    "/v1/v1/models"
)

# Routes only the master role (GATEWAY_API_KEY) may access. Virtual-key
# callers get a 403 regardless of their individual permissions.
MASTER_ONLY_PREFIXES = (
    "/v1/ui/rules-editor",
    "/v1/ui/api-keys",
    "/v1/ui/translator-debug",
    "/v1/ui/pricing",
    "/v1/ui/rejections",
    "/v1/ui/live",
    "/v1/ui/failures",
    "/v1/ui/provider",
    "/v1/ui/model",
    "/v1/ui/jobs",
    "/v1/ui/topology",
    "/v1/ui/providers-config",
    "/v1/config/",
    "/v1/openrouter/free-models",
    "/v1/fallback-model-evals",
    "/v1/admin/",
    "/auth/logout-all",
)

def _matches_path_prefix(path: str, prefix: str) -> bool:
    return path == prefix.rstrip("/") or path.startswith(prefix)


def _is_public_prefix_path(path: str) -> bool:
    return any(_matches_path_prefix(path, prefix) for prefix in PUBLIC_PREFIXES)


def is_public_path(path: str) -> bool:
    if path in PUBLIC_EXACT_PATHS:
        return True

    return _is_public_prefix_path(path)


def _is_valid_csrf_origin(request: Request) -> bool:
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site:
        return sec_fetch_site == "same-origin"
    origin = (request.headers.get("origin") or "").strip()
    host = (request.headers.get("host") or "").strip().lower()
    if not origin or not host:
        return False
    parsed_origin = urlparse(origin)
    return bool(parsed_origin.netloc) and parsed_origin.netloc.lower() == host


def requires_api_key(path: str) -> bool:
    return path not in OPTIONAL_AUTH_PATHS and not is_public_path(path)


def _accepts_anthropic_api_key(path: str) -> bool:
    return any(_matches_path_prefix(path, prefix) for prefix in ANTHROPIC_API_PREFIXES)


def _is_master_only_path(path: str) -> bool:
    return any(_matches_path_prefix(path, prefix) for prefix in MASTER_ONLY_PREFIXES)


def _matches_registered_route(request: Request) -> bool:
    try:
        if resolve_effective_http_route(request.scope, request.app.router.routes) is not None:
            return True
    except AccountingError:
        pass
    for route in request.app.router.routes:
        match, _ = route.matches(request.scope)
        if match is not Match.NONE:
            return True

    return False


def _tokens_match(provided: str | None, expected: str | None) -> bool:
    """Constant-time comparison of API keys to prevent timing attacks."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _extract_bearer_token(auth_header: str) -> str:
    parts = auth_header.split()

    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format",
        )
    return parts[1]


def _get_session_hmac_secret() -> bytes | None:
    secret = session_secret.get_session_secret(settings.gateway_api_key)
    if secret is None:
        logging.error(SESSION_HMAC_CONFIGURATION_ERROR)
    return secret


def is_session_hmac_configured() -> bool:
    return _get_session_hmac_secret() is not None


def _build_session_signature_payload(
    issued_at: int,
    expires_at: int,
    nonce: str,
    role: str = ROLE_MASTER,
    key_id: int | None = None,
    *,
    generation: int,
) -> bytes:
    # The "s2" prefix separates this payload from the pre-generation format so
    # no legacy signature can verify under any split of the new fields.
    key_id_token = str(key_id) if key_id is not None else ""
    return (
        f"s2.{issued_at}.{expires_at}.{generation}.{nonce}.{role}.{key_id_token}"
    ).encode()


def _build_session_signature(
    issued_at: int,
    expires_at: int,
    nonce: str,
    role: str = ROLE_MASTER,
    key_id: int | None = None,
    *,
    generation: int,
) -> str:
    secret = _get_session_hmac_secret()
    if secret is None:
        raise RuntimeError(SESSION_HMAC_CONFIGURATION_ERROR)
    return hmac.new(
        secret,
        _build_session_signature_payload(
            issued_at, expires_at, nonce, role, key_id, generation=generation
        ),
        hashlib.sha256,
    ).hexdigest()


def verify_session_hmac(
    signature: str,
    issued_at: int,
    expires_at: int,
    nonce: str,
    role: str = ROLE_MASTER,
    key_id: int | None = None,
    *,
    generation: int,
) -> bool:
    secret = _get_session_hmac_secret()
    if secret is None:
        return False
    expected_signature = hmac.new(
        secret,
        _build_session_signature_payload(
            issued_at, expires_at, nonce, role, key_id, generation=generation
        ),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(signature, expected_signature)


def create_authenticated_session(
    *,
    role: str = ROLE_MASTER,
    key_id: int | None = None,
    generation: int = 0,
    nonce: str | None = None,
) -> str:
    """Mint a session cookie value.

    ``nonce`` is passed only when renewing: the renewed cookie keeps the nonce
    so revoking it on logout also revokes every earlier copy.
    """
    issued_at = int(time.time())
    expires_at = issued_at + SESSION_TTL_SECONDS
    if nonce is None:
        nonce = secrets.token_urlsafe(24)
    key_id_token = str(key_id) if key_id is not None else ""
    signature = _build_session_signature(
        issued_at, expires_at, nonce, role, key_id, generation=generation
    )
    return (
        f"{issued_at}.{expires_at}.{generation}.{nonce}.{role}.{key_id_token}.{signature}"
    )


def set_authenticated_session_cookie(response: Response, session_id: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_id,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
        path="/",
    )


def clear_authenticated_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        secure=settings.session_cookie_secure,
        httponly=True,
        samesite="lax",
    )


def normalize_next_path(next_path: str | None) -> str:
    if not next_path or not next_path.startswith("/") or next_path.startswith("//"):
        return DEFAULT_UI_PATH

    # Browsers normalize backslashes to forward slashes before resolving a
    # Location header, so "/\evil.com" becomes a protocol-relative
    # "//evil.com" redirect even though it passed the "//" check above.
    # Control characters have no legitimate use in a same-site path either.
    if any(char == "\\" or ord(char) < 0x20 or ord(char) == 0x7F for char in next_path):
        return DEFAULT_UI_PATH

    if next_path == LOGIN_PATH or next_path.startswith(f"{LOGIN_PATH}?"):
        return DEFAULT_UI_PATH

    return next_path


def build_login_redirect_path(request: Request, next_path: str | None = None) -> str:
    target_path = normalize_next_path(next_path or f"{request.url.path}{f'?{request.url.query}' if request.url.query else ''}")
    return f"{LOGIN_PATH}?next={quote(target_path, safe='/?:=&')}"


def is_request_authenticated(request: Request) -> bool:
    return bool(getattr(request.state, "gateway_authenticated", False))


def _is_html_navigation(request: Request) -> bool:
    if request.method not in {"GET", "HEAD"}:
        return False

    accept_header = request.headers.get("accept", "")
    return "text/html" in accept_header.lower()


class _ParsedSession(NamedTuple):
    role: str
    key_id: int | None
    nonce: str
    expires_at: int
    issued_at: int
    generation: int


def _is_ascii_digits(value: str) -> bool:
    # Canonical decimal only (no leading zeros), so it round-trips through int().
    # The length cap keeps int() below its 4300-digit limit, which would raise.
    return (
        len(value) <= 19
        and value.isascii()
        and value.isdigit()
        and (value == "0" or value[0] != "0")
    )


def _parse_session_claims(session_id: str | None) -> _ParsedSession | None:
    """Return the signature- and expiry-validated claims of a session cookie.

    Only the 7-part ``issued.expires.generation.nonce.role.key_id.signature``
    format is accepted. Revocation is checked by the caller, not here.
    """
    if not session_id:
        return None

    parts = session_id.split(".")
    if len(parts) != 7:
        return None
    (
        issued_at_str,
        expires_at_str,
        generation_str,
        nonce,
        role,
        key_id_token,
        signature,
    ) = parts
    if role not in (ROLE_MASTER, ROLE_USER):
        return None
    # Canonical ASCII digits only: str.isdigit() accepts characters such as
    # "²" that int() rejects, and int() accepts "+5"/" 5"/"5_0"/"05" forms
    # that would let several cookie strings share one signature.
    numeric_fields = (issued_at_str, expires_at_str, generation_str)
    if not all(_is_ascii_digits(field) for field in numeric_fields):
        return None
    if key_id_token and not _is_ascii_digits(key_id_token):
        return None
    issued_at = int(issued_at_str)
    expires_at = int(expires_at_str)
    generation = int(generation_str)
    key_id: int | None
    if key_id_token:
        key_id = int(key_id_token)
    else:
        # ROLE_USER sessions must carry a key_id — a blank key_id_token on
        # a user-role cookie means either corruption or a forged attempt
        # to pass access_control checks without binding to a real key.
        if role == ROLE_USER:
            return None
        key_id = None

    if expires_at <= issued_at or expires_at <= int(time.time()):
        return None

    if not verify_session_hmac(
        signature, issued_at, expires_at, nonce, role, key_id, generation=generation
    ):
        return None
    return _ParsedSession(
        role=role,
        key_id=key_id,
        nonce=nonce,
        expires_at=expires_at,
        issued_at=issued_at,
        generation=generation,
    )


def _has_valid_session(session_id: str | None) -> bool:
    return _parse_session_claims(session_id) is not None


async def _lookup_virtual_key(db: ApiKeysDB, token: str) -> ApiKeyRecord | None:
    try:
        return await asyncio.to_thread(db.get_by_key, token)
    except Exception:
        logging.exception("Virtual key lookup failed")
        return None


def _apply_virtual_key_auth(request: Request, record: ApiKeyRecord) -> None:
    request.state.api_key_id = record.id
    if record.disabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=API_KEY_DISABLED_DETAIL,
        )
    request.state.api_key_role = ROLE_USER
    request.state.api_key_record = record


def _apply_deep_research_context_auth(
    request: Request,
    accounting_service: AccountingService,
    token: str,
) -> None:
    route = resolve_effective_http_route(request.scope, request.app.router.routes)
    if route is None or (route.method, route.route_template) not in _DEEP_RESEARCH_CHILD_ROUTES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=API_KEY_INVALID_DETAIL,
        )
    try:
        resolved = accounting_service.resolve_deep_research_context(token)
    except DeepResearchContextError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=API_KEY_INVALID_DETAIL,
        ) from None

    identity = resolved.auth_identity
    request.state.llmgateway_deep_research_context_token = token
    request.state.api_key_id = identity.api_key_id
    if identity.api_key_id is None:
        request.state.api_key_role = ROLE_MASTER
        request.state.api_key_record = None
        return
    request.state.api_key_role = ROLE_USER
    request.state.api_key_record = ApiKeyRecord(
        id=identity.api_key_id,
        name="deep-research-child",
        api_key="",
        budget_usd=None,
        spent_usd=0.0,
        rpm=None,
        tpm=None,
        allowed_models=list(identity.allowed_models),
    )


def _accounting_identity(
    request: Request,
) -> tuple[int | None, float | None, float, int | None, int | None]:
    record = getattr(request.state, "api_key_record", None)
    if record is None:
        return None, None, 0.0, None, None
    if not isinstance(record, ApiKeyRecord):
        raise AccountingValidationError
    budget_usd = record.budget_usd
    if budget_usd is not None and budget_usd < 0:
        budget_usd = None
    return record.id, budget_usd, record.spent_usd, record.rpm, record.tpm


async def _release_failed_admission(
    accounting_service: AccountingService,
    reservation: AccountingReservation,
) -> None:
    try:
        await accounting_service.release(reservation)
    except BaseException:
        logging.exception("Accounting admission cleanup failed")


def _admit_rate_limit_only(
    request: Request,
    services: "AppServices",
) -> None:
    """Enforce RPM/TPM for the _RATE_LIMIT_ONLY_ROUTES allowlist.

    AccountingService.reserve() owns RPM/TPM together with budget for every
    billed route. Routes without a policy skip reserve() entirely and
    therefore never touch the rate limiter -- this restores that enforcement
    for exactly the allowlisted routes (see the caller below), using the same
    RateLimiter instance and admit/attribute pairing as reserve()/release()
    so the sliding window stays consistent with billed routes, without
    reserving budget or an accounting session slot.
    """
    record = getattr(request.state, "api_key_record", None)
    if not isinstance(record, ApiKeyRecord):
        return
    if record.rpm is None and record.tpm is None:
        return
    request_id = getattr(request.state, "llmgateway_request_id", None)
    if not is_valid_request_id(request_id):
        raise AccountingValidationError
    error = services.rate_limiter.admit_request(
        request_id,
        record.id,
        rpm_limit=record.rpm,
        tpm_limit=record.tpm,
    )
    if error is not None:
        raise AccountingError(AccountingErrorCode.RATE_LIMITED)
    request.state.llmgateway_rate_limit_admission_key_id = record.id


async def _admit_accounting_if_needed(
    request: Request,
    services: "AppServices",
) -> str | None:
    route = resolve_effective_http_route(request.scope, request.app.router.routes)
    if route is None:
        return None
    policy = classify_billing_policy(route.method, route.route_template)
    if policy is None:
        if (route.method, route.route_template) in _RATE_LIMIT_ONLY_ROUTES:
            _admit_rate_limit_only(request, services)
        return None
    if get_accounting_request_context(request.scope) is not None:
        raise AccountingValidationError

    request_id = getattr(request.state, "llmgateway_request_id", None)
    if not is_valid_request_id(request_id):
        request.state.llmgateway_request_id = None
        raise AccountingValidationError
    accounting_service = services.accounting_service
    if not isinstance(accounting_service, AccountingService):
        raise AccountingValidationError

    child_token = getattr(
        request.state,
        "llmgateway_deep_research_context_token",
        None,
    )
    parent_event_id: str | None = None
    # Chat starts on the small floor; dispatch resizes the hold per attempt.
    estimate_usd = (
        services.usd_budget_ledger.admission_floor_usd
        if policy.operation == "chat"
        else services.usd_budget_ledger.default_estimate_usd
    )
    if child_token is None:
        api_key_id, budget_usd, spent_usd, rpm_limit, tpm_limit = (
            _accounting_identity(request)
        )
        video_followup = route.method == "GET" and route.route_template in {
            "/v1/videos/{job_id}", "/v1/videos/{job_id}/content",
        }
        if video_followup:
            estimate_usd = 0
        reservation = await accounting_service.reserve(
            request_id=request_id,
            api_key_id=api_key_id,
            budget_usd=budget_usd,
            spent_usd=spent_usd,
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            estimate_usd=estimate_usd,
            allow_partial=True,
            **({"allow_exhausted_zero": True} if video_followup else {}),
        )
    else:
        if not isinstance(child_token, str):
            raise AccountingValidationError
        child_admission = await accounting_service.reserve_deep_research_child(
            child_token,
            request_id=request_id,
            estimate_usd=estimate_usd,
            allow_partial=True,
        )
        reservation = child_admission.reservation
        api_key_id = reservation.api_key_id
        parent_event_id = child_admission.parent_event_id

    try:
        x_title = extract_request_x_title(request)
        context = AccountingRequestContext(
            method=route.method,
            route_template=route.route_template,
            policy=policy,
            request_id=request_id,
            reservation=reservation,
            parent_event_id=parent_event_id,
            x_title=x_title,
        )
        publish_accounting_request_context(request.scope, context)
        services.active_requests_registry.start(
            request_id=request_id,
            path=request.url.path,
            api_key_id=api_key_id,
            gateway_model=getattr(
                request.state,
                "llmgateway_gateway_model",
                None,
            ),
            operation=policy.operation,
            x_title=x_title,
        )
        request.state.llmgateway_active_request_id = request_id
        return request_id
    except BaseException as exc:
        try:
            take_accounting_request_context(request.scope)
        except AccountingError:
            logging.exception("Accounting context cleanup failed")
        try:
            services.active_requests_registry.finish(request_id)
        except BaseException:
            logging.exception("Active request admission cleanup failed")
        await _release_failed_admission(accounting_service, reservation)
        if isinstance(exc, AccountingError):
            raise
        if isinstance(exc, Exception):
            raise AccountingError(AccountingErrorCode.ACCOUNTING_FAILED) from None
        raise


def _finish_active_request(
    registry: ActiveRequestsRegistry,
    request_id: str | None,
) -> None:
    if request_id:
        registry.finish(request_id)


async def _authenticate_request(
    request: Request,
    services: "AppServices",
) -> tuple[bool, str | None]:
    api_keys_db = services.api_keys_db
    auth_header = await api_key_header(request)
    if auth_header:
        api_key = _extract_bearer_token(auth_header)
        if api_key.startswith(DEEP_RESEARCH_CONTEXT_TOKEN_PREFIX):
            accounting_service = services.accounting_service
            if not isinstance(accounting_service, AccountingService):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=API_KEY_INVALID_DETAIL,
                )
            _apply_deep_research_context_auth(
                request,
                accounting_service,
                api_key,
            )
            return True, "deep-research-context"
        if _tokens_match(api_key, settings.gateway_api_key):
            request.state.api_key_role = ROLE_MASTER
            request.state.api_key_id = None
            return True, "bearer"
        record = await _lookup_virtual_key(api_keys_db, api_key)
        if record is not None:
            _apply_virtual_key_auth(request, record)
            return True, "bearer-virtual"
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=API_KEY_INVALID_DETAIL,
        )

    if _accepts_anthropic_api_key(request.url.path):
        api_key = request.headers.get(ANTHROPIC_API_KEY_HEADER_NAME)
        if api_key:
            if _tokens_match(api_key, settings.gateway_api_key):
                request.state.api_key_role = ROLE_MASTER
                request.state.api_key_id = None
                return True, "x-api-key"
            record = await _lookup_virtual_key(api_keys_db, api_key)
            if record is not None:
                _apply_virtual_key_auth(request, record)
                return True, "x-api-key-virtual"
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=API_KEY_INVALID_DETAIL,
            )

    return await _authenticate_session_cookie(request, services)


async def _authenticate_session_cookie(
    request: Request,
    services: "AppServices",
) -> tuple[bool, str | None]:
    parsed_session = _parse_session_claims(request.cookies.get(SESSION_COOKIE_NAME))
    if parsed_session is None:
        return False, None
    sessions = services.ui_session_revocations
    if parsed_session.generation != sessions.generation or sessions.is_revoked(
        parsed_session.nonce
    ):
        return False, None
    role, key_id = parsed_session.role, parsed_session.key_id
    request.state.api_key_role = role
    request.state.api_key_id = key_id
    if role == ROLE_USER and key_id is not None:
        try:
            record = await asyncio.to_thread(services.api_keys_db.get_by_id, key_id)
        except Exception:
            logging.exception("Session key lookup failed")
            record = None
        if record is None or record.disabled:
            if record is not None and record.disabled:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=API_KEY_DISABLED_DETAIL,
                )
            return False, None
        request.state.api_key_record = record
    request.state.llmgateway_session_claims = parsed_session
    if parsed_session.expires_at - int(time.time()) < SESSION_RENEW_THRESHOLD_SECONDS:
        request.state.llmgateway_session_renewal = create_authenticated_session(
            role=role,
            key_id=key_id,
            generation=parsed_session.generation,
            nonce=parsed_session.nonce,
        )
    return True, "session"


async def _try_authenticate_session_only(
    request: Request,
    services: "AppServices",
) -> tuple[bool, str | None]:
    try:
        return await _authenticate_session_cookie(request, services)
    except HTTPException:
        return False, None


def _unauthorized_api_response() -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        content={"detail": "Missing or invalid Authorization header (Bearer token expected)"},
    )


def _api_key_disabled_response(request: Request) -> Response:
    if _is_html_navigation(request):
        login_url = html.escape(build_login_redirect_path(request), quote=True)
        return Response(
            content=f'''<!doctype html><html lang="en" data-i18n-page="access-denied">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title data-i18n="common:access.disabled.title">{API_KEY_DISABLED_HTML}</title>
<link rel="stylesheet" href="/static/theme.css"></head>
<body><main><h1 data-i18n="common:access.disabled.title">{API_KEY_DISABLED_HTML}</h1>
<p data-i18n="common:access.disabled.body">This API key is disabled. Sign in with another key.</p>
<a href="{login_url}" data-i18n="common:access.disabled.login">Sign in with another key</a>
</main><script src="/static/vendor/ui-runtime.bundle.js"></script>
<script src="/static/access-denied.js"></script></body></html>''',
            status_code=status.HTTP_403_FORBIDDEN,
            media_type="text/html",
        )
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={"detail": API_KEY_DISABLED_DETAIL},
    )


def _category_from_exc(exc: HTTPException) -> str:
    """Map an ``HTTPException`` raised inside the auth middleware body to an
    audit category.

    Scope: this only classifies rejections originating in ``api_key_auth``
    itself. Accounting admission failures use the credential-safe accounting
    HTTP envelope instead.
    """
    if exc.status_code == status.HTTP_401_UNAUTHORIZED:
        return "auth_invalid"
    if exc.status_code == status.HTTP_403_FORBIDDEN and exc.detail == API_KEY_DISABLED_DETAIL:
        return "key_disabled"
    if exc.status_code == status.HTTP_403_FORBIDDEN and exc.detail == API_KEY_INVALID_DETAIL:
        return "auth_invalid"
    if exc.status_code == status.HTTP_403_FORBIDDEN:
        return "unauthorized"
    return "unauthorized"


# Only these two admission codes were ever audited pre-refactor (budget and
# rate-limit exhaustion). Transient accounting states (ACCOUNTING_IN_FLIGHT,
# BUDGET_RESET_IN_PROGRESS, ...) are availability issues, not governance
# rejections attributable to the caller -- keep them out of the audit log.
_AUDITED_ADMISSION_REJECTION_CATEGORIES: dict[AccountingErrorCode, str] = {
    AccountingErrorCode.BUDGET_EXHAUSTED: "budget_exhausted",
    AccountingErrorCode.RATE_LIMITED: "rate_limited",
}


def _ip_blocked_response(retry_after: int) -> JSONResponse:
    if retry_after == PERMANENT_BLOCK:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": "IP address is permanently blocked. Contact the administrator."},
        )
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": "Too many failed authentication attempts. Try again later."},
        headers={"Retry-After": str(retry_after)},
    )


def _note_auth_failure(request: Request, guard: IpBlockGuard | None) -> None:
    """Count a failed authentication for the client IP and, when it crosses the
    threshold, audit the resulting block once (subsequent blocked requests are
    rejected silently to avoid flooding the rejection log)."""
    if guard is None:
        return
    ip = get_client_ip(request)
    if not ip:
        return
    blocked_seconds = guard.register_failure(ip)
    if blocked_seconds is not None:
        logging.warning(
            "IP %s blocked for %ss after %d consecutive failed auth attempts",
            ip,
            blocked_seconds,
            guard.max_failures,
        )
        record_request_rejection(
            request,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            reason=(
                f"IP blocked for {blocked_seconds}s after "
                f"{guard.max_failures} consecutive failed auth attempts"
            ),
            category="ip_blocked",
        )


def _note_auth_success(request: Request, guard: IpBlockGuard | None) -> None:
    if guard is None:
        return
    ip = get_client_ip(request)
    if ip:
        guard.register_success(ip)


async def _prepare_api_key_auth(
    request: Request,
    *,
    path: str,
    services: "AppServices",
) -> tuple[Response | None, str | None]:
    """Authenticate one request without crossing the downstream ASGI boundary."""
    guard = services.ip_block_guard
    request.state.gateway_authenticated = False
    request.state.gateway_auth_source = None
    # Default to no role rather than ROLE_MASTER: every `role == ROLE_MASTER`
    # check downstream must observe an explicit grant, not this placeholder.
    # Authentication always overwrites this before any endpoint runs.
    request.state.api_key_role = None
    request.state.api_key_id = None
    request.state.api_key_record = None
    request.state.llmgateway_session_claims = None
    request.state.llmgateway_session_renewal = None
    request.state.llmgateway_active_request_id = None
    request.state.llmgateway_deep_research_context_token = None
    request.state.llmgateway_rate_limit_admission_key_id = None

    try:
        if _is_public_prefix_path(path):
            return None, None

        if not requires_api_key(path):
            is_authenticated, auth_source = await _try_authenticate_session_only(
                request,
                services,
            )
            request.state.gateway_authenticated = is_authenticated
            request.state.gateway_auth_source = auth_source
            return None, None

        if guard is not None:
            client_ip = get_client_ip(request)
            if client_ip:
                retry_after = guard.check_blocked(client_ip)
                if retry_after is not None:
                    return _ip_blocked_response(retry_after), None

        is_authenticated, auth_source = await _authenticate_request(
            request,
            services,
        )
        request.state.gateway_authenticated = is_authenticated
        request.state.gateway_auth_source = auth_source

        if is_authenticated:
            _note_auth_success(request, guard)
            if (
                auth_source == "session"
                and request.method.upper() in _CSRF_MUTATING_METHODS
                and not _is_valid_csrf_origin(request)
            ):
                record_request_rejection(
                    request,
                    status_code=status.HTTP_403_FORBIDDEN,
                    reason="Cross-site request blocked by CSRF origin check",
                    category="csrf_invalid",
                )
                return (
                    JSONResponse(
                        status_code=status.HTTP_403_FORBIDDEN,
                        content={"detail": "Cross-site request blocked"},
                    ),
                    None,
                )
            if (
                _is_master_only_path(path)
                and getattr(request.state, "api_key_role", ROLE_MASTER) != ROLE_MASTER
            ):
                if _is_html_navigation(request):
                    return (
                        RedirectResponse(
                            url=MASTER_ONLY_REDIRECT_PATH,
                            status_code=status.HTTP_303_SEE_OTHER,
                        ),
                        None,
                    )
                record_request_rejection(
                    request,
                    status_code=403,
                    reason="This endpoint is reserved for the master API key",
                    category="master_only",
                )
                return (
                    JSONResponse(
                        status_code=status.HTTP_403_FORBIDDEN,
                        content={"detail": "This endpoint is reserved for the master API key"},
                    ),
                    None,
                )
            active_request_id = await _admit_accounting_if_needed(
                request,
                services,
            )
            return None, active_request_id

        if _is_html_navigation(request):
            response = RedirectResponse(
                url=build_login_redirect_path(request),
                status_code=status.HTTP_303_SEE_OTHER,
            )
            clear_authenticated_session_cookie(response)
            return response, None

        record_request_rejection(
            request,
            status_code=401,
            reason="Missing or invalid Authorization header",
            category="auth_invalid",
        )
        _note_auth_failure(request, guard)
        return _unauthorized_api_response(), None
    except HTTPException as exc:
        _finish_active_request(
            services.active_requests_registry,
            getattr(request.state, "llmgateway_active_request_id", None),
        )
        logging.warning(f"Error in authentication. {exc.detail} (Status: {exc.status_code})")
        category = _category_from_exc(exc)
        record_request_rejection(
            request,
            status_code=exc.status_code,
            reason=str(exc.detail),
            category=category,
        )
        if category == "auth_invalid":
            _note_auth_failure(request, guard)
        if exc.status_code == status.HTTP_403_FORBIDDEN and exc.detail == API_KEY_DISABLED_DETAIL:
            return _api_key_disabled_response(request), None
        return (
            JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}),
            None,
        )
    except AccountingError as exc:
        _finish_active_request(
            services.active_requests_registry,
            getattr(request.state, "llmgateway_active_request_id", None),
        )
        category = _AUDITED_ADMISSION_REJECTION_CATEGORIES.get(exc.code)
        if category is not None:
            failure = map_accounting_error(exc, use=AccountingHttpUse.ADMISSION)
            record_request_rejection(
                request,
                status_code=failure.status_code,
                reason=failure.detail,
                category=category,
            )
        else:
            logging.warning(f"Accounting admission rejected the request: {exc.code}")
        return (
            accounting_error_response(
                request,
                exc,
                use=AccountingHttpUse.ADMISSION,
            ),
            None,
        )
    except Exception as exc:
        _finish_active_request(
            services.active_requests_registry,
            getattr(request.state, "llmgateway_active_request_id", None),
        )
        logging.error(f"Internal server error: {exc}", exc_info=True)
        return (
            error_response(
                request,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal server error",
                error_type="internal_error",
            ),
            None,
        )


def _release_rate_limit_admission(
    request: Request,
    services: "AppServices",
) -> None:
    """Close the RateLimiter admission opened by _admit_rate_limit_only.

    Mirrors AccountingService.release()'s internal
    attribute_request_tokens(request_id, key_id, 0) call so a policy-less
    route's admission never leaks a request_events entry.
    """
    key_id = getattr(request.state, "llmgateway_rate_limit_admission_key_id", None)
    if key_id is None:
        return
    request_id = getattr(request.state, "llmgateway_request_id", None)
    try:
        services.rate_limiter.attribute_request_tokens(request_id, key_id, 0)
    except BaseException:
        logging.exception("Rate limit admission cleanup failed")


async def _release_unclaimed_accounting_context(
    request: Request,
    services: "AppServices",
) -> None:
    try:
        context = take_accounting_request_context(request.scope)
    except BaseException:
        logging.exception("Accounting context cleanup failed")
        return
    if context is None:
        return
    accounting_service = services.accounting_service
    if not isinstance(accounting_service, AccountingService):
        logging.error("Accounting context owner is unavailable during cleanup")
        return
    try:
        released = await accounting_service.release(context.reservation)
        if not isinstance(released, bool):
            logging.error("Accounting context cleanup returned an invalid result")
    except BaseException:
        logging.exception("Accounting context cleanup failed")


async def _cleanup_auth_ownership(
    request: Request,
    active_request_id: str | None,
    services: "AppServices",
) -> None:
    _release_rate_limit_admission(request, services)
    if response_observation_published(request.scope):
        return
    await _release_unclaimed_accounting_context(request, services)
    try:
        _finish_active_request(services.active_requests_registry, active_request_id)
    except BaseException:
        logging.exception("Active request cleanup failed")


def _bypasses_runtime_services(request: Request) -> bool:
    if request.url.path in RUNTIME_INDEPENDENT_PATHS:
        return True
    if _matches_registered_route(request):
        return False
    request.scope.setdefault("state", {})[UNMATCHED_ROUTE_STATE_KEY] = True
    return True


def _capture_app_services(request: Request) -> "AppServices":
    return cast("AppServices", request.app.state.services)


def _sets_session_cookie(headers: list[tuple[bytes, bytes]]) -> bool:
    # Login, logout and logout-all set or clear the cookie themselves; a
    # renewal must never override that.
    prefix = f"{SESSION_COOKIE_NAME}=".encode("latin-1")
    return any(
        name.lower() == b"set-cookie" and value.startswith(prefix)
        for name, value in headers
    )


def _session_renewal_header(session_id: str) -> tuple[bytes, bytes]:
    # Built through set_authenticated_session_cookie so the renewed cookie
    # keeps exactly the attributes of a freshly issued one.
    response = Response()
    set_authenticated_session_cookie(response, session_id)
    return next(
        (name, value)
        for name, value in response.raw_headers
        if name == b"set-cookie"
    )


def _send_with_session_renewal(send: Send, session_id: str) -> Send:
    async def send_wrapper(message: Message) -> None:
        if message["type"] == "http.response.start":
            headers = list(message.get("headers", []))
            if not _sets_session_cookie(headers):
                headers.append(_session_renewal_header(session_id))
                message = {**message, "headers": headers}
        await send(message)

    return send_wrapper


class ApiKeyAuthMiddleware:
    """Pure-ASGI auth boundary that preserves downstream BaseException identity."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive=receive)
        if _bypasses_runtime_services(request):
            await self.app(scope, receive, send)
            return

        services = _capture_app_services(request)
        path = request.url.path
        response, active_request_id = await _prepare_api_key_auth(
            request,
            path=path,
            services=services,
        )
        if response is not None:
            await response(scope, receive, send)
            return

        renewal = getattr(request.state, "llmgateway_session_renewal", None)
        if renewal is not None:
            send = _send_with_session_renewal(send, renewal)

        try:
            await self.app(scope, receive, send)
        except BaseException:
            await _cleanup_auth_ownership(
                request,
                active_request_id,
                services,
            )
            raise

        await _cleanup_auth_ownership(
            request,
            active_request_id,
            services,
        )


async def api_key_auth(request: Request, call_next):
    """Compatibility adapter for direct functional-middleware callers."""
    if _bypasses_runtime_services(request):
        return await call_next(request)

    services = _capture_app_services(request)
    path = request.url.path
    response, active_request_id = await _prepare_api_key_auth(
        request,
        path=path,
        services=services,
    )
    if response is not None:
        return response

    try:
        response = await call_next(request)
    except BaseException:
        await _cleanup_auth_ownership(
            request,
            active_request_id,
            services,
        )
        raise

    _release_rate_limit_admission(request, services)
    await _release_unclaimed_accounting_context(request, services)
    _finish_active_request(services.active_requests_registry, active_request_id)
    renewal = getattr(request.state, "llmgateway_session_renewal", None)
    if renewal is not None and not _sets_session_cookie(response.raw_headers):
        set_authenticated_session_cookie(response, renewal)
    return response
