"""Shared FastAPI dependencies: DB session, admin auth and client API-key auth."""

import secrets
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import GatewayError
from app.config import Settings
from app.db.models import ApiKey
from app.services.api_keys import find_active_key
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
