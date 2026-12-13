"""Step 2.4: Gemini embedding client (respx mocks)."""

import json
import math

import httpx
import pytest
import respx

from app.db.models import EMBEDDING_DIM
from app.providers.base import ProviderRateLimitError, ProviderUnavailableError
from app.providers.embeddings import GeminiEmbedder

URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent"


def _reply(values: list[float]) -> httpx.Response:
    return httpx.Response(200, json={"embedding": {"values": values}})


@pytest.fixture
async def embedder():  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient() as http:
        yield GeminiEmbedder(api_key="gem-test", http=http, model="gemini-embedding-2")


async def test_request_shape(embedder: GeminiEmbedder, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(URL).mock(return_value=_reply([0.1] * EMBEDDING_DIM))
    await embedder.embed("What is Redis?")
    sent = route.calls.last.request
    assert sent.headers["x-goog-api-key"] == "gem-test"
    assert json.loads(sent.content) == {
        "model": "models/gemini-embedding-2",
        "content": {"parts": [{"text": "task: sentence similarity | query: What is Redis?"}]},
        "outputDimensionality": EMBEDDING_DIM,
    }


async def test_returns_vector(embedder: GeminiEmbedder, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(URL).mock(return_value=_reply([0.5] * EMBEDDING_DIM))
    vector = await embedder.embed("hi")
    assert len(vector) == EMBEDDING_DIM
    assert vector[0] == 0.5


async def test_longer_vector_is_truncated_and_renormalized(
    embedder: GeminiEmbedder, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(URL).mock(return_value=_reply([1.0] * 3072))
    vector = await embedder.embed("hi")
    assert len(vector) == EMBEDDING_DIM
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


@pytest.mark.parametrize(
    "body",
    [{"embedding": {"values": [0.1] * 10}}, {"embedding": {}}, {"nothing": True}],
    ids=["too-short", "no-values", "no-embedding"],
)
async def test_bad_replies_are_unavailable(
    embedder: GeminiEmbedder, respx_mock: respx.MockRouter, body: dict
) -> None:
    respx_mock.post(URL).mock(return_value=httpx.Response(200, json=body))
    with pytest.raises(ProviderUnavailableError):
        await embedder.embed("hi")


async def test_rate_limit_is_typed(embedder: GeminiEmbedder, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(URL).mock(return_value=httpx.Response(429, json={"error": {"message": "x"}}))
    with pytest.raises(ProviderRateLimitError):
        await embedder.embed("hi")
