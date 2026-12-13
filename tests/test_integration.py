"""Step 2.8: the full request path, as one story, with every feature switched on.

Providers and the embedding API are mocked with respx; Postgres and Redis are real.

1. A key is created with a 6 requests/minute limit.
2. A prompt containing an email goes to `fast-ha`. Groq keeps failing (503), so after
   retries the gateway falls back to Gemini. Gemini only ever sees "[EMAIL_1]"; the
   client gets the real email back.
3. The same prompt again: exact cache hit, no provider call.
4. A paraphrase: semantic cache hit.
5. Two more cached requests use up the minute's budget; the next one gets 429.
6. /v1/usage and the requests table agree with all of the above.
"""

import json
from collections.abc import AsyncIterator
from decimal import Decimal

import httpx
import pytest
import respx
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from sqlalchemy import select

from app.config import Settings
from app.db.models import RequestLog
from app.main import create_app
from tests.conftest import ADMIN_HEADERS
from tests.vectors import near, unit

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"
)
EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent"
)

QUESTION = "My email is ravi@example.com. What is a vector database?"
PARAPHRASE = "My email is ravi@example.com. Explain vector databases."
# Embeddings are computed on the *masked* text.
VECTORS = {
    "My email is [EMAIL_1]. What is a vector database?": unit(0),
    "My email is [EMAIL_1]. Explain vector databases.": near(0, 0.97),
}
GEMINI_ANSWER = {
    "candidates": [
        {
            "content": {"parts": [{"text": "Hi [EMAIL_1], it stores embeddings."}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 500},
}
# fixture prices: gemini-4-hydrogen $10 in / $20 out per 1M tokens
GEMINI_COST = Decimal("0.02")


def _embed(request: httpx.Request) -> httpx.Response:
    text = json.loads(request.content)["content"]["parts"][0]["text"]
    masked = text.removeprefix("task: sentence similarity | query: ")
    return httpx.Response(200, json={"embedding": {"values": VECTORS[masked]}})


@pytest.fixture
async def app(settings: Settings, clean_db: None, clean_redis: None) -> FastAPI:
    return create_app(settings.model_copy(update={"semantic_cache_enabled": True}))


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


async def test_full_request_path(
    client: httpx.AsyncClient, app: FastAPI, respx_mock: respx.MockRouter
) -> None:
    groq = respx_mock.post(GROQ_URL).mock(return_value=httpx.Response(503, text="down"))
    gemini = respx_mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=GEMINI_ANSWER))
    embeddings = respx_mock.post(EMBED_URL).mock(side_effect=_embed)

    # 1. a key with a small per-minute budget
    created = await client.post(
        "/admin/keys",
        json={"name": "integration", "requests_per_minute": 6},
        headers=ADMIN_HEADERS,
    )
    headers = {"Authorization": f"Bearer {created.json()['key']}"}

    def ask(text: str) -> dict[str, object]:
        return {"model": "fast-ha", "messages": [{"role": "user", "content": text}]}

    # 2. primary down -> retries -> fallback; PII masked on the way out, restored on the way back
    first = await client.post("/v1/chat/completions", json=ask(QUESTION), headers=headers)
    assert first.status_code == 200, first.text
    assert first.headers["x-gateway-provider"] == "gemini"
    assert first.headers["x-gateway-fallback"] == "true"
    assert first.headers["x-gateway-attempts"] == "4"
    assert first.headers["x-cache"] == "miss"
    assert first.headers["x-pii-masked"] == "1"
    assert first.json()["choices"][0]["message"]["content"] == (
        "Hi ravi@example.com, it stores embeddings."
    )
    assert groq.call_count == 3
    for call in [*groq.calls, *gemini.calls, *embeddings.calls]:
        assert b"ravi@example.com" not in call.request.content

    # 3. identical request: exact cache, no provider or embedding call
    second = await client.post("/v1/chat/completions", json=ask(QUESTION), headers=headers)
    assert second.headers["x-cache"] == "exact"
    assert second.json()["choices"] == first.json()["choices"]

    # 4. paraphrase: semantic cache
    third = await client.post("/v1/chat/completions", json=ask(PARAPHRASE), headers=headers)
    assert third.headers["x-cache"] == "semantic"
    assert third.json()["choices"][0]["message"]["content"] == (
        "Hi ravi@example.com, it stores embeddings."
    )
    assert (groq.call_count, gemini.call_count) == (3, 1)

    # 5. use up the minute's budget (6), then get 429
    for _ in range(3):
        cached = await client.post("/v1/chat/completions", json=ask(QUESTION), headers=headers)
        assert cached.status_code == 200
    blocked = await client.post("/v1/chat/completions", json=ask(QUESTION), headers=headers)
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "rate_limit_exceeded"
    assert int(blocked.headers["retry-after"]) >= 1

    # 6. usage report and request log agree
    usage = (await client.get("/v1/usage", headers=headers)).json()["totals"]
    assert usage["requests"] == 7
    assert usage["cache_hits"] == 5
    assert Decimal(str(usage["cost_usd"])) == GEMINI_COST
    assert usage["cost_saved_usd"] > 0  # priced at the primary route (groq)

    async with app.state.session_factory() as session:
        rows = (await session.scalars(select(RequestLog).order_by(RequestLog.id))).all()
    assert [(r.status_code, r.cache, r.provider) for r in rows] == [
        (200, None, "gemini"),
        (200, "exact", None),
        (200, "semantic", None),
        (200, "exact", None),
        (200, "exact", None),
        (200, "exact", None),
        (429, None, None),
    ]
    assert rows[0].fallback_used is True
    assert rows[0].attempts == 4
    assert rows[0].upstream_model == "gemini-4-hydrogen"
    assert len({r.request_id for r in rows}) == 7
