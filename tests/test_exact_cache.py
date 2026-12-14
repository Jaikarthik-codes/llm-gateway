"""Step 2.3: exact-match response cache in Redis, keyed by a hash of the normalized request."""

import pytest
from redis.asyncio import Redis

from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.cache import ExactCache, cache_key


def _req(**overrides: object) -> ChatCompletionRequest:
    payload: dict[str, object] = {
        "model": "fast",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is Redis?"},
        ],
    }
    payload.update(overrides)
    return ChatCompletionRequest.model_validate(payload)


def _completion(content: str = "An in-memory store.") -> ChatCompletion:
    return ChatCompletion.create(
        model="fast", content=content, finish_reason="stop", prompt_tokens=9, completion_tokens=5
    )


# --- key ---


def test_key_is_stable_and_prefixed() -> None:
    key = cache_key(_req(), namespace="k1")
    assert key == cache_key(_req(), namespace="k1")
    assert key.startswith("cache:exact:v1:")


def test_surrounding_whitespace_does_not_change_the_key() -> None:
    padded = _req(
        messages=[
            {"role": "system", "content": "  Be brief.\n"},
            {"role": "user", "content": "What is Redis?  "},
        ]
    )
    assert cache_key(padded, "k1") == cache_key(_req(), "k1")


def test_stream_flag_does_not_change_the_key() -> None:
    assert cache_key(_req(stream=True), "k1") == cache_key(_req(), "k1")


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "smart"},
        {"temperature": 0.7},
        {"top_p": 0.5},
        {"max_tokens": 10},
        {"stop": ["END"]},
        {"messages": [{"role": "user", "content": "What is Postgres?"}]},
        {"messages": [{"role": "user", "content": "Be brief.\nWhat is Redis?"}]},
    ],
    ids=["model", "temperature", "top_p", "max_tokens", "stop", "content", "roles"],
)
def test_anything_that_changes_the_answer_changes_the_key(overrides: dict) -> None:
    assert cache_key(_req(**overrides), "k1") != cache_key(_req(), "k1")


def test_namespace_changes_the_key() -> None:
    assert cache_key(_req(), "key-a") != cache_key(_req(), "key-b")


# --- storage ---


@pytest.fixture
async def redis(clean_redis: None):  # type: ignore[no-untyped-def]
    import os

    client = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    yield client
    await client.aclose()


async def test_round_trip_with_ttl(redis: Redis) -> None:
    cache = ExactCache(redis, ttl_seconds=120)
    key = cache_key(_req(), "k1")
    assert await cache.get(key) is None
    await cache.set(key, _completion())
    cached = await cache.get(key)
    assert cached is not None
    assert cached.choices[0].message.content == "An in-memory store."
    assert 0 < await redis.ttl(key) <= 120


@pytest.mark.parametrize(
    ("content", "finish_reason"),
    [("", "stop"), (None, "stop"), ("partial", "content_filter")],
    ids=["empty", "none", "filtered"],
)
async def test_unfinished_or_empty_answers_are_not_stored(
    redis: Redis, content: str | None, finish_reason: str
) -> None:
    cache = ExactCache(redis, ttl_seconds=60)
    completion = ChatCompletion.create(
        model="fast",
        content=content,
        finish_reason=finish_reason,  # type: ignore[arg-type]
        prompt_tokens=1,
        completion_tokens=1,
    )
    key = cache_key(_req(), "k1")
    await cache.set(key, completion)
    assert await cache.get(key) is None


async def test_redis_failure_is_a_miss_not_an_error() -> None:
    broken = Redis.from_url("redis://localhost:1/0", socket_connect_timeout=0.2)
    cache = ExactCache(broken, ttl_seconds=60)
    key = cache_key(_req(), "k1")
    assert await cache.get(key) is None
    await cache.set(key, _completion())  # must not raise
    await broken.aclose()


async def test_corrupt_entry_is_a_miss(redis: Redis) -> None:
    cache = ExactCache(redis, ttl_seconds=60)
    key = cache_key(_req(), "k1")
    await redis.set(key, "{not json")
    assert await cache.get(key) is None
