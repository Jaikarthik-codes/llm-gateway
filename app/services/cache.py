"""Exact-match response cache in Redis.

The key is a SHA-256 of a canonical JSON of everything that changes the answer (model,
messages, sampling options), so identical requests share one entry. The cache is
best-effort: a Redis problem is logged and treated as a miss, never as an error.
"""

import hashlib
import json
import logging
from dataclasses import dataclass

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.schemas.chat import ChatCompletion, ChatCompletionRequest

logger = logging.getLogger(__name__)

KEY_PREFIX = "cache:exact:v1:"
CACHEABLE_FINISH_REASONS = frozenset({"stop", "length"})


def cache_key(request: ChatCompletionRequest, namespace: str) -> str:
    canonical = {
        "namespace": namespace,
        "model": request.model,
        "messages": [[m.role, (m.content or "").strip()] for m in request.messages],
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_tokens": request.output_token_limit,
        "stop": request.stop_sequences,
        # `stream` is left out on purpose: streamed and normal calls share entries.
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return KEY_PREFIX + hashlib.sha256(blob.encode()).hexdigest()


def is_cacheable(completion: ChatCompletion) -> bool:
    choice = completion.choices[0]
    return bool(choice.message.content) and choice.finish_reason in CACHEABLE_FINISH_REASONS


@dataclass(frozen=True)
class CacheMode:
    """What the client allows, from its standard Cache-Control request header."""

    read: bool = True
    write: bool = True

    @classmethod
    def from_header(cls, value: str | None) -> "CacheMode":
        directives = {part.strip().lower() for part in (value or "").split(",")}
        if "no-store" in directives:
            return cls(read=False, write=False)
        if "no-cache" in directives:
            return cls(read=False, write=True)
        return cls()


class ExactCache:
    def __init__(self, redis: Redis, ttl_seconds: int, enabled: bool = True) -> None:
        self._redis = redis
        self._ttl = ttl_seconds
        self.enabled = enabled

    async def get(self, key: str) -> ChatCompletion | None:
        if not self.enabled:
            return None
        try:
            raw = await self._redis.get(key)
        except RedisError as exc:
            logger.warning("cache read failed", extra={"error_type": type(exc).__name__})
            return None
        if raw is None:
            return None
        try:
            return ChatCompletion.model_validate_json(raw)
        except ValidationError:
            logger.warning("ignoring corrupt cache entry")
            return None

    async def set(self, key: str, completion: ChatCompletion) -> None:
        if not self.enabled or not is_cacheable(completion):
            return
        try:
            await self._redis.set(key, completion.model_dump_json(), ex=self._ttl)
        except RedisError as exc:
            logger.warning("cache write failed", extra={"error_type": type(exc).__name__})
