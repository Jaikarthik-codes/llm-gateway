"""Per-API-key rate limits in Redis.

Requests per minute: a sliding-window log. Each allowed request is a member of a sorted
set scored by its timestamp; members older than 60s are dropped. The check-and-add runs
as one Lua script, so it stays correct with many gateway workers.

Tokens per day (UTC): we cannot know a request's tokens before the provider answers, so we
check the day's total before calling a provider and add the real count afterwards. This is
a soft limit: one request may overshoot it.

Redis problems fail open (the request is allowed and a warning is logged): for a gateway,
staying available matters more than exact limits.
"""

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60
DAY_SECONDS = 86400

# KEYS[1] = sorted set; ARGV = now_ms, window_ms, limit, member
# Returns {allowed (1/0), requests in window, ms until a slot frees up}
_SLIDING_WINDOW = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', tonumber(ARGV[1]) - tonumber(ARGV[2]))
local count = redis.call('ZCARD', KEYS[1])
if count < tonumber(ARGV[3]) then
  redis.call('ZADD', KEYS[1], ARGV[1], ARGV[4])
  redis.call('PEXPIRE', KEYS[1], ARGV[2])
  return {1, count + 1, 0}
end
local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
return {0, count, tonumber(oldest[2]) + tonumber(ARGV[2]) - tonumber(ARGV[1])}
"""


@dataclass(frozen=True)
class Limits:
    requests_per_minute: int
    tokens_per_day: int


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after: float = 0.0
    limit_kind: Literal["requests", "tokens"] | None = None


class RateLimiter:
    def __init__(self, redis: Redis, clock: Callable[[], float] = time.time) -> None:
        self._redis = redis
        self._clock = clock
        self._script = redis.register_script(_SLIDING_WINDOW)

    def _tokens_key(self, key_id: str) -> str:
        day = datetime.fromtimestamp(self._clock(), tz=UTC).strftime("%Y%m%d")
        return f"ratelimit:tokens:{key_id}:{day}"

    def _seconds_to_midnight(self) -> float:
        now = datetime.fromtimestamp(self._clock(), tz=UTC)
        midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return (midnight - now).total_seconds()

    async def check_requests(self, key_id: str, limits: Limits) -> RateDecision:
        limit = limits.requests_per_minute
        now_ms = int(self._clock() * 1000)
        try:
            allowed, count, retry_ms = await self._script(
                keys=[f"ratelimit:rpm:{key_id}"],
                args=[now_ms, WINDOW_SECONDS * 1000, limit, f"{now_ms}-{uuid.uuid4().hex}"],
            )
        except RedisError as exc:
            logger.warning(
                "rate limiter unavailable, allowing", extra={"error": type(exc).__name__}
            )
            return RateDecision(allowed=True, limit=limit, remaining=limit)
        if allowed:
            return RateDecision(allowed=True, limit=limit, remaining=max(0, limit - int(count)))
        return RateDecision(
            allowed=False,
            limit=limit,
            remaining=0,
            retry_after=max(0.0, int(retry_ms) / 1000),
            limit_kind="requests",
        )

    async def check_tokens(self, key_id: str, limits: Limits) -> RateDecision:
        limit = limits.tokens_per_day
        try:
            used = int(await self._redis.get(self._tokens_key(key_id)) or 0)
        except RedisError as exc:
            logger.warning(
                "rate limiter unavailable, allowing", extra={"error": type(exc).__name__}
            )
            return RateDecision(allowed=True, limit=limit, remaining=limit)
        if used < limit:
            return RateDecision(allowed=True, limit=limit, remaining=limit - used)
        return RateDecision(
            allowed=False,
            limit=limit,
            remaining=0,
            retry_after=self._seconds_to_midnight(),
            limit_kind="tokens",
        )

    async def add_tokens(self, key_id: str, tokens: int) -> None:
        if tokens <= 0:
            return
        key = self._tokens_key(key_id)
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incrby(key, tokens)
                pipe.expire(key, 2 * DAY_SECONDS)
                await pipe.execute()
        except RedisError as exc:
            logger.warning("could not record token usage", extra={"error": type(exc).__name__})
