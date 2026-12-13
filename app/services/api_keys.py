"""API key generation, hashing and lookup.

Keys are 256-bit random strings, so a fast SHA-256 hash is safe to store (brute force is
not feasible) and lets us find a key with one indexed lookup. The plain key is returned
only once, at creation.
"""

import hashlib
import secrets
import uuid
from collections.abc import Sequence

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ApiKey

KEY_PREFIX = "gw_"
DISPLAY_PREFIX_LENGTH = len(KEY_PREFIX) + 8


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


async def create_key(
    session: AsyncSession,
    name: str,
    *,
    requests_per_minute: int | None = None,
    tokens_per_day: int | None = None,
) -> tuple[ApiKey, str]:
    raw_key = generate_key()
    api_key = ApiKey(
        name=name,
        key_prefix=raw_key[:DISPLAY_PREFIX_LENGTH],
        key_hash=hash_key(raw_key),
        requests_per_minute=requests_per_minute,
        tokens_per_day=tokens_per_day,
    )
    session.add(api_key)
    await session.commit()
    await session.refresh(api_key)
    return api_key, raw_key


async def list_keys(session: AsyncSession) -> Sequence[ApiKey]:
    result = await session.scalars(select(ApiKey).order_by(ApiKey.created_at.desc()))
    return result.all()


async def revoke_key(session: AsyncSession, key_id: uuid.UUID) -> ApiKey | None:
    """Soft-revoke a key. Revoking twice keeps the first timestamp."""
    statement = (
        update(ApiKey)
        .where(ApiKey.id == key_id)
        .values(revoked_at=func.coalesce(ApiKey.revoked_at, func.now()))
        .returning(ApiKey)
    )
    api_key = await session.scalar(statement)
    await session.commit()
    return api_key


async def find_active_key(session: AsyncSession, raw_key: str) -> ApiKey | None:
    statement = select(ApiKey).where(
        ApiKey.key_hash == hash_key(raw_key), ApiKey.revoked_at.is_(None)
    )
    return await session.scalar(statement)
