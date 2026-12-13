"""Step 2.4: semantic cache: similar last user message + same context -> cached answer."""

from collections.abc import Callable

import pytest
from fastapi import FastAPI
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.models import CacheEntry
from app.providers.base import ProviderUnavailableError
from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.semantic_cache import SemanticCache, context_hash, split_last_user_message
from tests.vectors import near, unit


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        if text not in self.vectors:
            raise ProviderUnavailableError("gemini", "embedding failed")
        return self.vectors[text]


def _req(question: str, system: str = "Be brief.", model: str = "fast") -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
        }
    )


ANSWER = ChatCompletion.create(
    model="fast", content="Paris.", finish_reason="stop", prompt_tokens=8, completion_tokens=2
)
VECTORS = {
    "What is the capital of France?": unit(0),
    "Which city is France's capital?": near(0, 0.97),
    "What is the capital of Germany?": near(0, 0.90),
    "How do I bake bread?": unit(5),
}


@pytest.fixture
async def session_factory(migrated_db: str, clean_db: None):  # type: ignore[no-untyped-def]
    engine = create_async_engine(migrated_db)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def make_cache(session_factory: async_sessionmaker) -> Callable[..., SemanticCache]:
    def make(threshold: float = 0.95, ttl: int = 3600) -> SemanticCache:
        return SemanticCache(
            session_factory, FakeEmbedder(VECTORS), threshold=threshold, ttl_seconds=ttl
        )

    return make


async def _store(cache: SemanticCache, request: ChatCompletionRequest, ns: str = "k1") -> None:
    vector = await cache.embed_query(request)
    assert vector is not None
    await cache.store(request, ns, vector, ANSWER)


async def _lookup(cache: SemanticCache, request: ChatCompletionRequest, ns: str = "k1"):  # type: ignore[no-untyped-def]
    vector = await cache.embed_query(request)
    assert vector is not None
    return await cache.lookup(request, ns, vector)


# --- pure helpers ---


def test_split_takes_the_last_user_message() -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "model": "fast",
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": " second "},
            ],
        }
    )
    query, context = split_last_user_message(request)
    assert query == "second"
    assert context == [["user", "first"], ["assistant", "ok"]]


def test_context_hash_ignores_the_last_user_message_only() -> None:
    assert context_hash(_req("a")) == context_hash(_req("b"))
    assert context_hash(_req("a")) != context_hash(_req("a", system="Be verbose."))


# --- lookups ---


async def test_similar_question_is_a_hit(make_cache: Callable[..., SemanticCache]) -> None:
    cache = make_cache()
    await _store(cache, _req("What is the capital of France?"))
    hit = await _lookup(cache, _req("Which city is France's capital?"))
    assert hit is not None
    assert hit.completion.choices[0].message.content == "Paris."
    assert hit.similarity == pytest.approx(0.97, abs=1e-4)


@pytest.mark.parametrize(
    "question",
    ["What is the capital of Germany?", "How do I bake bread?"],
    ids=["below-threshold", "unrelated"],
)
async def test_dissimilar_question_is_a_miss(
    make_cache: Callable[..., SemanticCache], question: str
) -> None:
    cache = make_cache()
    await _store(cache, _req("What is the capital of France?"))
    assert await _lookup(cache, _req(question)) is None


async def test_threshold_is_configurable(make_cache: Callable[..., SemanticCache]) -> None:
    cache = make_cache(threshold=0.85)
    await _store(cache, _req("What is the capital of France?"))
    assert await _lookup(cache, _req("What is the capital of Germany?")) is not None


@pytest.mark.parametrize(
    "other",
    [
        {"system": "Answer in French."},
        {"model": "smart"},
    ],
    ids=["different-context", "different-model"],
)
async def test_different_context_or_model_is_a_miss(
    make_cache: Callable[..., SemanticCache], other: dict
) -> None:
    cache = make_cache()
    await _store(cache, _req("What is the capital of France?"))
    assert await _lookup(cache, _req("Which city is France's capital?", **other)) is None


async def test_namespaces_are_isolated(make_cache: Callable[..., SemanticCache]) -> None:
    cache = make_cache()
    await _store(cache, _req("What is the capital of France?"), ns="key-a")
    assert await _lookup(cache, _req("Which city is France's capital?"), ns="key-b") is None


async def test_expired_entries_are_ignored(
    make_cache: Callable[..., SemanticCache], session_factory: async_sessionmaker
) -> None:
    cache = make_cache()
    await _store(cache, _req("What is the capital of France?"))
    async with session_factory() as session:
        await session.execute(update(CacheEntry).values(expires_at=CacheEntry.created_at))
        await session.commit()
    assert await _lookup(cache, _req("Which city is France's capital?")) is None


async def test_hit_count_is_incremented(
    make_cache: Callable[..., SemanticCache], session_factory: async_sessionmaker
) -> None:
    cache = make_cache()
    await _store(cache, _req("What is the capital of France?"))
    await _lookup(cache, _req("Which city is France's capital?"))
    await _lookup(cache, _req("What is the capital of France?"))
    async with session_factory() as session:
        entry = (await session.scalars(select(CacheEntry))).one()
    assert entry.hit_count == 2
    assert entry.prompt == "What is the capital of France?"


async def test_embedding_failure_returns_none(make_cache: Callable[..., SemanticCache]) -> None:
    cache = make_cache()
    assert await cache.embed_query(_req("not in the fake embedder")) is None


async def test_unfinished_answers_are_not_stored(
    make_cache: Callable[..., SemanticCache], session_factory: async_sessionmaker
) -> None:
    cache = make_cache()
    request = _req("What is the capital of France?")
    vector = await cache.embed_query(request)
    assert vector is not None
    filtered = ChatCompletion.create(
        model="fast",
        content="",
        finish_reason="content_filter",
        prompt_tokens=1,
        completion_tokens=0,
    )
    await cache.store(request, "k1", vector, filtered)
    async with session_factory() as session:
        assert (await session.scalars(select(CacheEntry))).all() == []


async def test_database_errors_are_misses_not_failures() -> None:
    engine = create_async_engine("postgresql+asyncpg://gateway:gateway@localhost:1/none")
    cache = SemanticCache(
        async_sessionmaker(engine), FakeEmbedder(VECTORS), threshold=0.9, ttl_seconds=60
    )
    request = _req("What is the capital of France?")
    assert await cache.lookup(request, "k1", unit(0)) is None
    await cache.store(request, "k1", unit(0), ANSWER)  # must not raise
    await engine.dispose()


async def test_disabled_cache_is_inert(app: FastAPI) -> None:
    cache = SemanticCache(None, None, threshold=0.9, ttl_seconds=60, enabled=False)  # type: ignore[arg-type]
    request = _req("What is the capital of France?")
    assert await cache.embed_query(request) is None
