"""Request/response models for the admin API-key endpoints."""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

KeyName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class CreateKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: KeyName


class KeyInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    key_prefix: str
    created_at: datetime
    revoked_at: datetime | None


class CreatedKey(KeyInfo):
    key: str  # the full key: shown only in this response


class KeyList(BaseModel):
    object: Literal["list"] = "list"
    data: list[KeyInfo]
