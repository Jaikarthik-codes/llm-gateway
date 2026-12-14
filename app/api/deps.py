"""Shared FastAPI dependencies: DB session, admin auth and client API-key auth."""

import secrets
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import GatewayError, rate_limited
from app.config import Settings
from app.db.models import ApiKey
from app.services.api_keys import find_active_key
from app.services.ratelimit import Limits, RateLimiter
from app.services.request_log import call_record

# auto_error=False: we raise our own OpenAI-style 401 instead of FastAPI's default.
_admin_bearer = HTTPBearer(scheme_name="AdminToken", auto_error=False)
_client_bearer = HTTPBearer(scheme_name="ApiKey", auto_error=False)

Credentials = HTTPAuthorizationCredentials | None


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        yield session


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]


def _unauthorized(message: str, code: str) -> GatewayError:
    return GatewayError(
        status.HTTP_401_UNAUTHORIZED, message, code=code, headers={"WWW-Authenticate": "Bearer"}
    )


async def require_admin(
    settings: SettingsDep, credentials: Annotated[Credentials, Depends(_admin_bearer)]
) -> None:
    expected = settings.admin_token.get_secret_value()
    # compare_digest takes the same time whatever the input, so timing leaks nothing.
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode(), expected.encode()
    ):
        raise _unauthorized("Invalid or missing admin token.", "invalid_admin_token")


async def require_api_key(
    request: Request,
    session: SessionDep,
    credentials: Annotated[Credentials, Depends(_client_bearer)],
) -> ApiKey:
    if credentials is None:
        raise _unauthorized(
            "Missing API key. Send 'Authorization: Bearer <key>'.", "invalid_api_key"
        )
    api_key = await find_active_key(session, credentials.credentials)
    if api_key is None:
        raise _unauthorized("Invalid or revoked API key.", "invalid_api_key")
    if (record := call_record(request)) is not None:
        record.api_key_id = api_key.id
    return api_key


AdminDep = Depends(require_admin)
ApiKeyDep = Annotated[ApiKey, Depends(require_api_key)]


def key_limits(api_key: ApiKey, settings: Settings) -> Limits:
    return Limits(
        requests_per_minute=api_key.requests_per_minute or settings.rate_limit_requests_per_minute,
        tokens_per_day=api_key.tokens_per_day or settings.rate_limit_tokens_per_day,
    )


async def enforce_request_limit(
    request: Request, response: Response, api_key: ApiKeyDep, settings: SettingsDep
) -> ApiKey:
    """Requests-per-minute limit, checked on every authenticated LLM call."""
    limiter: RateLimiter = request.app.state.rate_limiter
    decision = await limiter.check_requests(str(api_key.id), key_limits(api_key, settings))
    if not decision.allowed:
        raise rate_limited("requests", decision.limit, decision.retry_after)
    response.headers["x-ratelimit-limit-requests"] = str(decision.limit)
    response.headers["x-ratelimit-remaining-requests"] = str(decision.remaining)
    return api_key


RateLimitedKeyDep = Annotated[ApiKey, Depends(enforce_request_limit)]
