"""Request/response models for the admin API-key endpoints."""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

KeyName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class CreateKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: KeyName
    # Optional per-key limits; omit to use the gateway defaults.
    requests_per_minute: int | None = Field(default=None, ge=1)
    tokens_per_day: int | None = Field(default=None, ge=1)


class KeyInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    key_prefix: str
    created_at: datetime
    revoked_at: datetime | None
    requests_per_minute: int | None
    tokens_per_day: int | None


class CreatedKey(KeyInfo):
    key: str  # the full key: shown only in this response


class KeyList(BaseModel):
    object: Literal["list"] = "list"
    data: list[KeyInfo]
