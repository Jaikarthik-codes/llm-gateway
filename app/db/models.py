"""Database tables (SQLAlchemy 2.x typed declarative models)."""

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Gemini embeddings support 768/1536/3072 dims (Matryoshka); 768 is cheap to store and
# fits pgvector's 2000-dim index limit. Must match the embedding call's output_dimensionality.
EMBEDDING_DIM = 768

# Stable constraint names so Alembic migrations are predictable.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class ApiKey(Base):
    """A client API key. Only the SHA-256 hash of the key is stored."""

    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100))
    # First characters of the key, safe to show in listings to identify it.
    key_prefix: Mapped[str] = mapped_column(String(16))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Per-key rate limits; NULL means "use the gateway default".
    requests_per_minute: Mapped[int | None] = mapped_column(Integer)
    tokens_per_day: Mapped[int | None] = mapped_column(Integer)


class RequestLog(Base):
    """One row per call to the gateway."""

    __tablename__ = "requests"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64))
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL")
    )
    provider: Mapped[str | None] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(100))
    # The provider's own model id that answered (after any fallback).
    upstream_model: Mapped[str | None] = mapped_column(String(100))
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    latency_ms: Mapped[int] = mapped_column(Integer)
    status_code: Mapped[int] = mapped_column(Integer)
    # Provider calls made (retries + fallbacks); provider above is the one that answered.
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    # "exact" or "semantic" when served from cache (no provider called), else NULL.
    cache: Mapped[str | None] = mapped_column(String(16))
    # List-price cost in USD (0 for cache hits; NULL if unknown or the call failed).
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(14, 8))
    # For cache hits: what the call would have cost at the model's primary route.
    cost_saved_usd: Mapped[Decimal | None] = mapped_column(Numeric(14, 8))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )

    __table_args__ = (Index("ix_requests_api_key_id_created_at", "api_key_id", "created_at"),)


class CacheEntry(Base):
    """A cached chat completion, searchable by the embedding of the last user message."""

    __tablename__ = "cache_entries"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    # API key id, or "shared" when the cache is shared across keys.
    namespace: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(100))
    # Hash of every message except the last user message, plus sampling options.
    context_hash: Mapped[str] = mapped_column(String(64))
    prompt: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    response: Mapped[dict[str, Any]] = mapped_column(JSONB)
    hit_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

    __table_args__ = (
        Index("ix_cache_entries_lookup", "namespace", "model", "context_hash"),
        # HNSW index for fast approximate cosine-similarity search.
        Index(
            "ix_cache_entries_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
