"""Semantic cache: reuse an answer when a new question means the same as a cached one.

We embed only the last user message. A cached entry matches when it has the same model,
namespace (API key) and *context* (every other message plus sampling options, hashed),
and its embedding's cosine similarity is at least `threshold`. The context check stops
"same question, different system prompt or conversation" from returning a wrong answer.

Best effort, like the exact cache: embedding or database errors are logged as misses.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.db.models import CacheEntry
from app.providers.base import ProviderError
from app.providers.embeddings import Embedder
from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.cache import is_cacheable

logger = logging.getLogger(__name__)


def split_last_user_message(request: ChatCompletionRequest) -> tuple[str, list[list[str]]]:
    """Return (last user message text, every other message as [role, text])."""
    messages = request.messages
    last_user = max(i for i, m in enumerate(messages) if m.role == "user")
    context = [
        [m.role, (m.content or "").strip()] for i, m in enumerate(messages) if i != last_user
    ]
    return (messages[last_user].content or "").strip(), context


def context_hash(request: ChatCompletionRequest) -> str:
    _, context = split_last_user_message(request)
    canonical = {
        "context": context,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_tokens": request.output_token_limit,
        "stop": request.stop_sequences,
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


@dataclass(frozen=True)
class SemanticHit:
    completion: ChatCompletion
    similarity: float


class SemanticCache:
    def __init__(
        self,
        session_factory: async_sessionmaker,
        embedder: Embedder,
        *,
        threshold: float,
        ttl_seconds: int,
        enabled: bool = True,
    ) -> None:
        self._sessions = session_factory
        self._embedder = embedder
        self.threshold = threshold
        self._ttl = timedelta(seconds=ttl_seconds)
        self.enabled = enabled

    async def embed_query(self, request: ChatCompletionRequest) -> list[float] | None:
        if not self.enabled:
            return None
        query, _ = split_last_user_message(request)
        try:
            return await self._embedder.embed(query)
        except ProviderError as exc:
            logger.warning(
                "embedding failed, skipping semantic cache",
                extra={"error_type": type(exc).__name__},
            )
            return None

    async def lookup(
        self, request: ChatCompletionRequest, namespace: str, embedding: list[float]
    ) -> SemanticHit | None:
        distance = CacheEntry.embedding.cosine_distance(embedding)
        statement = (
            select(CacheEntry.id, CacheEntry.response, distance.label("distance"))
            .where(
                CacheEntry.namespace == namespace,
                CacheEntry.model == request.model,
                CacheEntry.context_hash == context_hash(request),
                CacheEntry.expires_at > datetime.now(UTC),
            )
            .order_by(distance)
            .limit(1)
        )
        try:
            async with self._sessions() as session:
                row = (await session.execute(statement)).first()
                if row is None or 1 - row.distance < self.threshold:
                    return None
                await session.execute(
                    update(CacheEntry)
                    .where(CacheEntry.id == row.id)
                    .values(hit_count=CacheEntry.hit_count + 1)
                )
                await session.commit()
        except (SQLAlchemyError, OSError) as exc:
            logger.warning("semantic cache lookup failed", extra={"error_type": type(exc).__name__})
            return None
        return SemanticHit(
            completion=ChatCompletion.model_validate(row.response), similarity=1 - row.distance
        )

    async def store(
        self,
        request: ChatCompletionRequest,
        namespace: str,
        embedding: list[float],
        completion: ChatCompletion,
    ) -> None:
        if not self.enabled or not is_cacheable(completion):
            return
        query, _ = split_last_user_message(request)
        entry = CacheEntry(
            namespace=namespace,
            model=request.model,
            context_hash=context_hash(request),
            prompt=query,
            embedding=embedding,
            response=completion.model_dump(mode="json"),
            expires_at=datetime.now(UTC) + self._ttl,
        )
        try:
            async with self._sessions() as session:
                session.add(entry)
                await session.commit()
        except (SQLAlchemyError, OSError) as exc:
            logger.warning("semantic cache write failed", extra={"error_type": type(exc).__name__})
