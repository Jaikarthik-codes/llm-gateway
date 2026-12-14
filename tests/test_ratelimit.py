"""Step 2.5: per-key requests-per-minute (sliding window) and tokens-per-day limits."""

import os
from datetime import UTC, datetime

import pytest
from redis.asyncio import Redis

from app.services.ratelimit import Limits, RateLimiter

# 2026-12-13 23:59:00 UTC
START = datetime(2026, 12, 13, 23, 59, tzinfo=UTC).timestamp()


class FakeClock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> float:
        return self.now


@pytest.fixture
async def redis(clean_redis: None):  # type: ignore[no-untyped-def]
    client = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    yield client
    await client.aclose()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def limiter(redis: Redis, clock: FakeClock) -> RateLimiter:
    return RateLimiter(redis, clock=clock)


LIMITS = Limits(requests_per_minute=3, tokens_per_day=100)


async def test_allows_up_to_the_limit_then_denies(limiter: RateLimiter, clock: FakeClock) -> None:
    for expected_remaining in (2, 1, 0):
        decision = await limiter.check_requests("k1", LIMITS)
        assert decision.allowed
        assert decision.remaining == expected_remaining
        clock.now += 10
    denied = await limiter.check_requests("k1", LIMITS)
    assert not denied.allowed
    assert denied.limit_kind == "requests"
    # the oldest request (t=0) leaves the window at t=60; now is t=30
    assert denied.retry_after == pytest.approx(30, abs=0.01)


async def test_window_slides(limiter: RateLimiter, clock: FakeClock) -> None:
    for _ in range(3):
        await limiter.check_requests("k1", LIMITS)
    clock.now += 60.001
    assert (await limiter.check_requests("k1", LIMITS)).allowed


async def test_denied_requests_do_not_use_up_the_window(
    limiter: RateLimiter, clock: FakeClock
) -> None:
    for _ in range(3):
        await limiter.check_requests("k1", LIMITS)
    for _ in range(5):
        assert not (await limiter.check_requests("k1", LIMITS)).allowed
    clock.now += 60.001
    assert (await limiter.check_requests("k1", LIMITS)).remaining == 2


async def test_keys_are_independent(limiter: RateLimiter) -> None:
    for _ in range(3):
        await limiter.check_requests("k1", LIMITS)
    assert (await limiter.check_requests("k2", LIMITS)).allowed


async def test_tokens_per_day(limiter: RateLimiter, clock: FakeClock) -> None:
    allowed = await limiter.check_tokens("k1", LIMITS)
    assert (allowed.allowed, allowed.remaining) == (True, 100)
    await limiter.add_tokens("k1", 60)
    assert (await limiter.check_tokens("k1", LIMITS)).remaining == 40
    await limiter.add_tokens("k1", 50)  # soft limit: one request may overshoot
    denied = await limiter.check_tokens("k1", LIMITS)
    assert not denied.allowed
    assert denied.limit_kind == "tokens"
    assert denied.remaining == 0
    assert denied.retry_after == pytest.approx(60)  # until midnight UTC


async def test_token_budget_resets_on_a_new_utc_day(limiter: RateLimiter, clock: FakeClock) -> None:
    await limiter.add_tokens("k1", 500)
    assert not (await limiter.check_tokens("k1", LIMITS)).allowed
    clock.now += 61  # 00:00:01 next day
    assert (await limiter.check_tokens("k1", LIMITS)).allowed


async def test_token_keys_expire(limiter: RateLimiter, redis: Redis) -> None:
    await limiter.add_tokens("k1", 5)
    [key] = await redis.keys("ratelimit:tokens:*")
    assert 0 < await redis.ttl(key) <= 2 * 86400


async def test_redis_outage_fails_open() -> None:
    broken = Redis.from_url("redis://localhost:1/0", socket_connect_timeout=0.2)
    limiter = RateLimiter(broken)
    assert (await limiter.check_requests("k1", LIMITS)).allowed
    assert (await limiter.check_tokens("k1", LIMITS)).allowed
    await limiter.add_tokens("k1", 10)  # must not raise
    await broken.aclose()
