"""Step 2.4 end to end: a similar question is answered from the semantic cache."""

import json

import httpx
import pytest
import respx
from fastapi import FastAPI
from sqlalchemy import select

from app.config import Settings, load_settings
from app.db.models import RequestLog
from tests.conftest import auth_headers
from tests.vectors import near, unit

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_OK = {
    "choices": [{"message": {"content": "cached answer"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}


@pytest.fixture
def groq(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(200, json=GROQ_OK))


EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent"
)
EMBEDDINGS = {
    "What is a cache?": unit(0),
    "what's a cache": near(0, 0.98),
    "What is a database?": unit(9),
}


def _embed_by_text(request: httpx.Request) -> httpx.Response:
    text = json.loads(request.content)["content"]["parts"][0]["text"]
    question = text.removeprefix("task: sentence similarity | query: ")
    return httpx.Response(200, json={"embedding": {"values": EMBEDDINGS[question]}})


@pytest.fixture
def settings() -> Settings:
    """These tests run with the semantic cache switched on."""
    return load_settings(env_file=None).model_copy(update={"semantic_cache_enabled": True})


@pytest.fixture
def embeddings(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(EMBED_URL).mock(side_effect=_embed_by_text)


def _ask(question: str) -> dict[str, object]:
    return {"model": "fast", "messages": [{"role": "user", "content": question}]}


async def test_similar_question_is_a_semantic_hit(
    client: httpx.AsyncClient, app: FastAPI, groq: respx.Route, embeddings: respx.Route
) -> None:
    headers = await auth_headers(client)
    first = await client.post(
        "/v1/chat/completions", json=_ask("What is a cache?"), headers=headers
    )
    second = await client.post("/v1/chat/completions", json=_ask("what's a cache"), headers=headers)

    assert first.headers["x-cache"] == "miss"
    assert second.status_code == 200
    assert second.headers["x-cache"] == "semantic"
    assert float(second.headers["x-cache-similarity"]) == pytest.approx(0.98, abs=1e-3)
    assert second.json()["choices"][0]["message"]["content"] == "cached answer"
    assert groq.call_count == 1
    assert embeddings.call_count == 2  # one per request; reused for lookup and store

    async with app.state.session_factory() as session:
        rows = (await session.scalars(select(RequestLog).order_by(RequestLog.id))).all()
    assert [r.cache for r in rows] == [None, "semantic"]


async def test_unrelated_question_misses_the_semantic_cache(
    client: httpx.AsyncClient, groq: respx.Route, embeddings: respx.Route
) -> None:
    headers = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask("What is a cache?"), headers=headers)
    other = await client.post(
        "/v1/chat/completions", json=_ask("What is a database?"), headers=headers
    )
    assert other.headers["x-cache"] == "miss"
    assert groq.call_count == 2


async def test_exact_hit_skips_the_embedding_call(
    client: httpx.AsyncClient, groq: respx.Route, embeddings: respx.Route
) -> None:
    headers = await auth_headers(client)
    await client.post("/v1/chat/completions", json=_ask("What is a cache?"), headers=headers)
    again = await client.post(
        "/v1/chat/completions", json=_ask("What is a cache?"), headers=headers
    )
    assert again.headers["x-cache"] == "exact"
    assert embeddings.call_count == 1


async def test_embedding_outage_does_not_break_requests(
    client: httpx.AsyncClient, groq: respx.Route, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(EMBED_URL).mock(return_value=httpx.Response(503, text="down"))
    headers = await auth_headers(client)
    response = await client.post(
        "/v1/chat/completions", json=_ask("What is a cache?"), headers=headers
    )
    assert response.status_code == 200
    assert response.headers["x-cache"] == "miss"


@pytest.mark.respx(assert_all_called=False)  # the embedding route must stay uncalled
async def test_no_store_skips_the_embedding_call(
    client: httpx.AsyncClient, groq: respx.Route, embeddings: respx.Route
) -> None:
    headers = {**await auth_headers(client), "Cache-Control": "no-store"}
    response = await client.post(
        "/v1/chat/completions", json=_ask("What is a cache?"), headers=headers
    )
    assert response.status_code == 200
    assert embeddings.call_count == 0  # nothing will be read or stored, so no embedding
