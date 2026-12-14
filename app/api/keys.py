"""Admin endpoints: create, list and revoke client API keys."""

import uuid

from fastapi import APIRouter, status

from app.api.deps import AdminDep, SessionDep
from app.api.errors import GatewayError
from app.schemas.keys import CreatedKey, CreateKeyRequest, KeyInfo, KeyList
from app.services import api_keys

router = APIRouter(prefix="/admin/keys", tags=["admin"], dependencies=[AdminDep])


@router.post("", status_code=status.HTTP_201_CREATED, response_model=CreatedKey)
async def create_key(body: CreateKeyRequest, session: SessionDep) -> CreatedKey:
    api_key, raw_key = await api_keys.create_key(
        session,
        body.name,
        requests_per_minute=body.requests_per_minute,
        tokens_per_day=body.tokens_per_day,
    )
    return CreatedKey(**KeyInfo.model_validate(api_key).model_dump(), key=raw_key)


@router.get("", response_model=KeyList)
async def list_keys(session: SessionDep) -> KeyList:
    keys = await api_keys.list_keys(session)
    return KeyList(data=[KeyInfo.model_validate(k) for k in keys])


@router.delete("/{key_id}", response_model=KeyInfo)
async def revoke_key(key_id: uuid.UUID, session: SessionDep) -> KeyInfo:
    api_key = await api_keys.revoke_key(session, key_id)
    if api_key is None:
        raise GatewayError(status.HTTP_404_NOT_FOUND, "API key not found.", code="key_not_found")
    return KeyInfo.model_validate(api_key)
